use serde::Serialize;
use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tauri::{Manager, RunEvent, WebviewWindowBuilder};
use uuid::Uuid;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const HEALTH_POLL_TIMEOUT: Duration = Duration::from_secs(30);
const HEALTH_POLL_INTERVAL: Duration = Duration::from_millis(150);

/// Local API connection configuration exposed to the webview via `get_api_config`
/// and injected as `window.__POLYP_API_BASE__` / `window.__POLYP_API_TOKEN__`.
#[derive(Clone, Debug, Serialize)]
pub struct ApiConfig {
    pub api_base: String,
    pub token: String,
}

/// Managed application state owning the local Python FastAPI sidecar process.
pub struct SidecarState {
    pub config: ApiConfig,
    child: Arc<Mutex<Option<Child>>>,
}

impl SidecarState {
    fn new(config: ApiConfig, child: Option<Child>) -> Self {
        Self {
            config,
            child: Arc::new(Mutex::new(child)),
        }
    }

    /// Cleanly terminate and reap the sidecar child process (idempotent).
    pub fn terminate_sidecar(&self) {
        let mut guard = match self.child.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(mut child) = guard.take() {
            kill_and_reap_child(&mut child);
        }
    }
}

impl Drop for SidecarState {
    fn drop(&mut self) {
        self.terminate_sidecar();
    }
}

fn kill_and_reap_child(child: &mut Child) {
    let pid = child.id();
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }

    #[cfg(target_os = "windows")]
    {
        // Terminate the entire process tree on Windows so no Python workers linger.
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .creation_flags(CREATE_NO_WINDOW)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }

    #[cfg(not(target_os = "windows"))]
    {
        let _ = pid;
    }

    let _ = child.kill();
    let _ = child.wait();
}

/// Bind an ephemeral free loopback port on `127.0.0.1`.
fn find_free_loopback_port() -> io::Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    drop(listener);
    Ok(port)
}

/// Generate a 256-bit cryptographically random per-launch hex API token.
fn generate_api_token() -> String {
    format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple())
}

/// Resolve platform-appropriate app-local data directory for SORCE Polyp Vision.
fn resolve_data_dir() -> PathBuf {
    if let Ok(explicit) = env::var("POLYP_DATA_DIR") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }

    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app_data) = env::var("LOCALAPPDATA") {
            return PathBuf::from(local_app_data).join("SORCEPolypVision");
        }
        if let Ok(user_profile) = env::var("USERPROFILE") {
            return PathBuf::from(user_profile)
                .join("AppData")
                .join("Local")
                .join("SORCEPolypVision");
        }
        return PathBuf::from("SORCEPolypVision");
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = env::var("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("SORCEPolypVision");
        }
        return PathBuf::from(".polyp_vision_data");
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Ok(xdg) = env::var("XDG_DATA_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("SORCEPolypVision");
            }
        }
        if let Ok(home) = env::var("HOME") {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("SORCEPolypVision");
        }
        PathBuf::from(".polyp_vision_data")
    }
}

/// Locate the bundled PyInstaller sidecar executable next to the Tauri binary, if present.
fn find_bundled_sidecar() -> Option<PathBuf> {
    let exe_path = env::current_exe().ok()?;
    let exe_dir = exe_path.parent()?;

    let bin_name = if cfg!(target_os = "windows") {
        "polyp-vision-sidecar.exe"
    } else {
        "polyp-vision-sidecar"
    };

    let candidates = [
        exe_dir.join(bin_name),
        exe_dir.join("polyp-vision-sidecar").join(bin_name),
        exe_dir
            .join("sidecar")
            .join("polyp-vision-sidecar")
            .join(bin_name),
        exe_dir.join("sidecar").join(bin_name),
        // macOS .app/Contents/MacOS -> .app/Contents/Resources/sidecar/...
        exe_dir
            .join("..")
            .join("Resources")
            .join("sidecar")
            .join("polyp-vision-sidecar")
            .join(bin_name),
        exe_dir
            .join("..")
            .join("Resources")
            .join("sidecar")
            .join(bin_name),
    ];

    candidates.into_iter().find(|p| p.is_file())
}

/// Walk up parent directories looking for the repository root containing `src/polyp_vision/api/main.py`.
fn find_repo_root() -> Option<PathBuf> {
    let mut roots_to_probe: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = env::current_dir() {
        roots_to_probe.push(cwd);
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(parent) = exe.parent() {
            roots_to_probe.push(parent.to_path_buf());
        }
    }
    roots_to_probe.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")));

    for start in roots_to_probe {
        let mut cursor = Some(start.as_path());
        while let Some(dir) = cursor {
            if dir
                .join("src")
                .join("polyp_vision")
                .join("api")
                .join("main.py")
                .is_file()
            {
                return Some(dir.to_path_buf());
            }
            cursor = dir.parent();
        }
    }
    None
}

/// Find the workspace virtualenv Python executable in dev mode, falling back to system Python.
fn find_dev_python(repo_root: &Path) -> PathBuf {
    let venv_candidates = if cfg!(target_os = "windows") {
        vec![
            repo_root.join(".venv").join("Scripts").join("python.exe"),
            repo_root.join(".venv").join("bin").join("python"),
        ]
    } else {
        vec![
            repo_root.join(".venv").join("bin").join("python"),
            repo_root.join(".venv").join("bin").join("python3"),
        ]
    };

    for candidate in venv_candidates {
        if candidate.is_file() {
            return candidate;
        }
    }

    if cfg!(target_os = "windows") {
        PathBuf::from("python")
    } else {
        PathBuf::from("python3")
    }
}

/// Spawn the local FastAPI sidecar bound strictly to `127.0.0.1:<port>`.
fn spawn_sidecar(port: u16, token: &str, data_dir: &Path) -> io::Result<Child> {
    fs::create_dir_all(data_dir)?;

    let mut cmd = if let Some(sidecar_bin) = find_bundled_sidecar() {
        let mut c = Command::new(&sidecar_bin);
        c.args(["--host", "127.0.0.1", "--port", &port.to_string()]);
        if let Some(parent) = sidecar_bin.parent() {
            c.current_dir(parent);
            let bundled_models = parent.join("models");
            if bundled_models.is_dir() {
                c.env("POLYP_MODELS_DIR", &bundled_models);
                c.env("U2NET_HOME", bundled_models.join("rembg"));
                c.env("HF_HOME", bundled_models.join(".cache").join("huggingface"));
            }
        }
        c
    } else {
        let repo_root = find_repo_root().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                "Could not locate bundled polyp-vision-sidecar binary or repository src/polyp_vision/api/main.py",
            )
        })?;
        let python_bin = find_dev_python(&repo_root);
        let src_dir = repo_root.join("src");
        let pythonpath = match env::var("PYTHONPATH") {
            Ok(existing) if !existing.trim().is_empty() => {
                let sep = if cfg!(target_os = "windows") { ";" } else { ":" };
                format!("{}{}{}", src_dir.display(), sep, existing)
            }
            _ => src_dir.display().to_string(),
        };

        let mut c = Command::new(python_bin);
        c.args([
            "-m",
            "uvicorn",
            "polyp_vision.api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--log-level",
            "info",
        ]);
        c.current_dir(&repo_root);
        c.env("PYTHONPATH", pythonpath);
        c.env("POLYP_REPO_ROOT", &repo_root);
        let models_dir = repo_root.join("models");
        if models_dir.is_dir() {
            c.env("POLYP_MODELS_DIR", &models_dir);
            c.env("U2NET_HOME", models_dir.join("rembg"));
            c.env("HF_HOME", models_dir.join(".cache").join("huggingface"));
        }
        c
    };

    cmd.env("POLYP_DATA_DIR", data_dir)
        .env("POLYP_API_TOKEN", token)
        .env("POLYP_PORT", port.to_string())
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::null());

    #[cfg(target_os = "windows")]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    cmd.spawn()
}

/// Issue a lightweight loopback HTTP/1.1 `GET /api/health` check with zero external HTTP crate bloat.
fn probe_health_once(port: u16) -> bool {
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    let mut stream = match TcpStream::connect_timeout(&addr, Duration::from_millis(500)) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(750)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));

    let request = format!(
        "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(request.as_bytes()).is_err() {
        return false;
    }

    let mut buf = [0u8; 256];
    let n = match stream.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return false,
    };
    let head = String::from_utf8_lossy(&buf[..n]);
    head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200")
}

/// Poll `http://127.0.0.1:<port>/api/health` until ready, child exits early, or timeout elapses.
fn wait_for_sidecar_health(port: u16, child: &mut Child, timeout: Duration) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(Some(status)) = child.try_wait() {
            return Err(format!(
                "Python sidecar exited prematurely with status {status}"
            ));
        }
        if probe_health_once(port) {
            return Ok(());
        }
        thread::sleep(HEALTH_POLL_INTERVAL);
    }
    Err(format!(
        "Timed out after {}s waiting for http://127.0.0.1:{port}/api/health",
        timeout.as_secs()
    ))
}

/// Tauri IPC command returning the ephemeral local API base URL and per-launch token.
#[tauri::command]
fn get_api_config(state: tauri::State<'_, SidecarState>) -> ApiConfig {
    state.config.clone()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![get_api_config])
        .setup(|app| {
            let port = find_free_loopback_port()
                .map_err(|e| format!("Failed to allocate loopback port: {e}"))?;
            let token = generate_api_token();
            let data_dir = resolve_data_dir();
            let api_base = format!("http://127.0.0.1:{port}");

            let mut child = spawn_sidecar(port, &token, &data_dir)
                .map_err(|e| format!("Failed to launch local Python sidecar: {e}"))?;

            if let Err(err) = wait_for_sidecar_health(port, &mut child, HEALTH_POLL_TIMEOUT) {
                kill_and_reap_child(&mut child);
                return Err(err.into());
            }

            let api_config = ApiConfig {
                api_base: api_base.clone(),
                token: token.clone(),
            };
            app.manage(SidecarState::new(api_config, Some(child)));

            // Inject window globals before React mounts so frontend/src/lib/api.ts
            // automatically targets the ephemeral loopback sidecar and sends X-Polyp-Token.
            let base_json = serde_json::to_string(&api_base)?;
            let token_json = serde_json::to_string(&token)?;
            let init_script = format!(
                "window.__POLYP_API_BASE__ = {base_json}; window.__POLYP_API_TOKEN__ = {token_json};"
            );

            let win_cfg = app
                .config()
                .app
                .windows
                .first()
                .cloned()
                .ok_or_else(|| "Missing main window configuration in tauri.conf.json".to_string())?;

            WebviewWindowBuilder::from_config(app.handle(), &win_cfg)?
                .initialization_script(&init_script)
                .build()?;

            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building SORCE Polyp Vision Tauri application");

    app.run(|app_handle, event| match event {
        RunEvent::ExitRequested { .. } | RunEvent::Exit => {
            if let Some(state) = app_handle.try_state::<SidecarState>() {
                state.terminate_sidecar();
            }
        }
        RunEvent::WindowEvent {
            event: tauri::WindowEvent::Destroyed,
            ..
        } => {
            if app_handle.webview_windows().is_empty() {
                if let Some(state) = app_handle.try_state::<SidecarState>() {
                    state.terminate_sidecar();
                }
            }
        }
        _ => {}
    });
}
