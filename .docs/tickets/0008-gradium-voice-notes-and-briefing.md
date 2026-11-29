---
id: "0008"
title: "Optional online voice: dictate field notes and read the dive briefing aloud (Gradium)"
status: review
priority: high
branch: "feat/gradium-voice"
depends_on: []
tags: [ui, cloud, voice]
---

# 0008 — Optional Online Voice via Gradium

## Goal
When the field station is online, divers can speak their notes instead of typing (wet hands on the boat) and the team can listen to the dive briefing. Offline behaviour stays unchanged.

## Context & References
- `.docs/decisions.md` ADR-010
- `src/polyp_vision/api/routes/voice.py`, `frontend/src/lib/voice.ts`, `TriageCard.tsx`, `DiveBriefCard.tsx`

## Acceptance Criteria
- [x] `GRADIUM_API_KEY` setting; `/api/health` reports `gradium_configured`
- [x] Mic button next to "Optional field notes" appends the English transcript
- [x] "Listen" button on the Offline Dive-Team Briefing plays it (voice "Marlowe"), Stop ends it
- [x] Without key → 503 "needs a GRADIUM_API_KEY"; without internet → 503 "needs an internet connection"
- [x] Docs updated (README, ADR-010)
- [ ] `.env.example` gets `GRADIUM_API_KEY=` (agent hook blocks access to `.env*`; add by hand)

## Implementation & Verification Notes
- `tests/api/test_voice.py` (fake Gradium): 4 passed; with `tests/api/test_core_and_batch.py` 15 passed.
- Live relay check: TTS → 391 KB WAV; that WAV through ASR → "coral C, three looks a bit pale on the left side."
- Headless Chromium with the TTS WAV as fake microphone: dictation filled the note, triage ran on it, Listen → `/api/voice/speak` 200 `audio/wav`, Stop/Listen toggle works; 0 console errors, 0 failed requests.
- `npm run build` (tsc + vite) passes.
