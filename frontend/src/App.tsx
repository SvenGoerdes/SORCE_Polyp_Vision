import { useCallback, useEffect, useMemo, useState } from "react";
import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import type { NavTab } from "./lib/types";
import {
  getHealth,
  getModelsStatus,
  getSessionMatches,
  listMeasurements,
} from "./lib/api";
import { TopNav } from "./components/layout/TopNav";
import { ToastStack, type ToastItem, type ToastTone } from "./components/ui/Toast";
import { ImportView } from "./views/ImportView";
import { MatchReviewView } from "./views/MatchReviewView";
import { ReviewWorkbench } from "./views/ReviewWorkbench";
import { AnalyticsView } from "./views/AnalyticsView";
import { ExportView } from "./views/ExportView";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      refetchOnWindowFocus: false,
      staleTime: 10_000,
    },
  },
});

function AppShell() {
  const [activeTab, setActiveTab] = useState<NavTab>("import");
  const [selectedNurseryId, setSelectedNurseryId] = useState<number | null>(null);
  const [activeSessionId, setActiveSessionId] = useState<number | null>(null);
  const [selectedMeasurementId, setSelectedMeasurementId] = useState<number | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const pushToast = useCallback(
    (tone: ToastTone, title: string, description?: string) => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      setToasts((prev) => [...prev.slice(-3), { id, tone, title, description }]);
      window.setTimeout(() => {
        setToasts((prev) => prev.filter((t) => t.id !== id));
      }, 5200);
    },
    []
  );

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: getHealth,
    refetchInterval: 30_000,
  });

  const modelsQuery = useQuery({
    queryKey: ["models-status"],
    queryFn: getModelsStatus,
    staleTime: 60_000,
  });

  const allMeasurementsQuery = useQuery({
    queryKey: ["measurements", selectedNurseryId, activeSessionId],
    queryFn: () =>
      listMeasurements({
        nursery_id: selectedNurseryId ?? undefined,
        session_id: activeSessionId ?? undefined,
      }),
  });

  // Derive latest session ID when activeSessionId is not explicitly set so Match Review badge stays populated across ALL 5 views
  const latestSessionId = useMemo(() => {
    if (activeSessionId != null) return activeSessionId;
    const list = allMeasurementsQuery.data ?? [];
    if (list.length === 0) return null;
    let maxSid = list[0].session_id;
    for (const m of list) {
      if (m.session_id > maxSid) maxSid = m.session_id;
    }
    return maxSid;
  }, [activeSessionId, allMeasurementsQuery.data]);

  const pendingReviewCount = useMemo(() => {
    const list = allMeasurementsQuery.data ?? [];
    return list.filter((m) => m.review_status === "pending").length;
  }, [allMeasurementsQuery.data]);

  const sessionMatchesQuery = useQuery({
    queryKey: ["session-matches", latestSessionId],
    queryFn: () => getSessionMatches(latestSessionId!),
    enabled: latestSessionId != null,
  });

  const unconfirmedMatchCount = useMemo(() => {
    const data = sessionMatchesQuery.data;
    if (!data) return 0;
    return Math.max(0, data.summary.total - data.summary.confirmed);
  }, [sessionMatchesQuery.data]);

  const handleBatchComplete = useCallback(
    ({
      sessionId,
      nurseryId,
      goToMatchReview,
    }: {
      sessionId: number;
      nurseryId: number;
      goToMatchReview: boolean;
    }) => {
      setSelectedNurseryId(nurseryId);
      setActiveSessionId(sessionId);
      setSelectedMeasurementId(null);
      setActiveTab(goToMatchReview ? "match-review" : "review");
    },
    []
  );

  const handleJumpToMeasurement = useCallback((measurementId: number) => {
    setSelectedMeasurementId(measurementId);
    setActiveSessionId(null);
    setActiveTab("review");
  }, []);

  // Support lightweight cross-view navigation events (e.g. ExportView "Review now →" or Analytics "Open Export →")
  useEffect(() => {
    const validTabs: NavTab[] = ["import", "match-review", "review", "analytics", "export"];
    const handler = (evt: Event) => {
      const detail = (evt as CustomEvent<string>).detail as NavTab | undefined;
      if (detail && validTabs.includes(detail)) {
        setActiveTab(detail);
      }
    };
    window.addEventListener("sorce:nav", handler);
    return () => window.removeEventListener("sorce:nav", handler);
  }, []);

  return (
    <div className="min-h-screen bg-[var(--color-bg-page)] text-[var(--color-text-primary)] flex flex-col">
      <TopNav
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        badges={{
          matchReviewCount: unconfirmedMatchCount,
          pendingReviewCount,
        }}
        health={healthQuery.data}
        modelsStatus={modelsQuery.data}
        healthError={healthQuery.isError}
      />

      <div className="flex-1 min-h-0">
        {activeTab === "import" && (
          <ImportView
            selectedNurseryId={selectedNurseryId}
            onSelectNursery={setSelectedNurseryId}
            onBatchComplete={handleBatchComplete}
            onToast={pushToast}
          />
        )}

        {activeTab === "match-review" && (
          <MatchReviewView
            nurseryId={selectedNurseryId}
            activeSessionId={activeSessionId}
            onSelectSession={setActiveSessionId}
            onConfirmed={(sid) => {
              setActiveSessionId(sid);
              setSelectedMeasurementId(null);
              setActiveTab("review");
            }}
            onGoToImport={() => setActiveTab("import")}
            onToast={pushToast}
          />
        )}

        {activeTab === "review" && (
          <ReviewWorkbench
            nurseryId={selectedNurseryId}
            sessionId={activeSessionId}
            selectedMeasurementId={selectedMeasurementId}
            onSelectMeasurement={setSelectedMeasurementId}
            onGoToImport={() => setActiveTab("import")}
            onContinueToAnalytics={() => setActiveTab("analytics")}
            onToast={pushToast}
          />
        )}

        {activeTab === "analytics" && (
          <AnalyticsView
            nurseryId={selectedNurseryId}
            onSelectNursery={setSelectedNurseryId}
            onJumpToMeasurement={handleJumpToMeasurement}
          />
        )}

        {activeTab === "export" && (
          <ExportView
            nurseryId={selectedNurseryId}
            onSelectNursery={setSelectedNurseryId}
          />
        )}
      </div>

      <ToastStack items={toasts} onDismiss={dismissToast} />
    </div>
  );
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <AppShell />
    </QueryClientProvider>
  );
}
