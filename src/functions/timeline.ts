import type { IIIClient } from "iii-sdk";
import type {
  CompressedObservation,
  Session,
  TimelineEntry,
} from "../types.js";
import { KV } from "../state/schema.js";
import { StateKV } from "../state/kv.js";
import { recordAccessBatch } from "./access-tracker.js";
import { logger } from "../logger.js";
import { readTurnText, withoutObservationSource } from "./observation-source.js";

import { recallVisibility } from "./recall-visibility.js";
import { matchesRecall, recallOptions, type RecallOptions } from "../state/recall-filter.js";
export function registerTimelineFunction(sdk: IIIClient, kv: StateKV): void {
  sdk.registerFunction("mem::timeline", 
    async (data: RecallOptions & {
      anchor: string;
      project?: string;
      before?: number;
      after?: number;
    }) => {
      const options = recallOptions(data);
      const visible = await recallVisibility(kv);
      const before = Math.max(0, Math.floor(data.before ?? 5));
      const after = Math.max(0, Math.floor(data.after ?? 5));

      if (!data.anchor || typeof data.anchor !== "string") {
        return { entries: [], anchor: data.anchor, reason: "invalid_anchor" };
      }

      let anchorTime: number;
      let anchorHit: { sid: string; id: string } | undefined;
      const isoPattern = /^\d{4}-\d{2}-\d{2}/;
      if (isoPattern.test(data.anchor)) {
        anchorTime = new Date(data.anchor).getTime();
        if (isNaN(anchorTime)) {
          return { entries: [], anchor: data.anchor, reason: "invalid_date" };
        }
      } else {
        const searchResults = await findByKeyword(
          kv,
          data.anchor,
          data.project,
          options,
        );
        if (searchResults.length === 0) {
          return { entries: [], anchor: data.anchor, reason: "no_match" };
        }
        anchorHit = searchResults[0];
        anchorTime = new Date(searchResults[0].timestamp).getTime();
      }

      const sessions = await kv.list<Session>(KV.sessions);
      const filtered = data.project
        ? sessions.filter((s) => s.project === data.project)
        : sessions;

      const allObs: Array<CompressedObservation & { sid: string }> = [];
      for (const session of filtered) {
        const observations = await kv.list<CompressedObservation>(
          KV.observations(session.id),
        );
        for (const obs of observations) {
          if (matchesRecall(obs, options) && (!visible || await visible(obs, session.id)) && obs.title && obs.timestamp) {
            allObs.push({ ...obs, sid: session.id });
          }
        }
      }

      allObs.sort(
        (a, b) =>
          new Date(a.timestamp).getTime() - new Date(b.timestamp).getTime(),
      );

      let anchorIdx = anchorHit ? allObs.findIndex(r => r.id === anchorHit.id && r.sid === anchorHit.sid) : 0;
      if (anchorIdx < 0) return { entries: [], anchor: data.anchor, reason: "no_match" };
      let minDist = Infinity;
      for (let i = 0; !anchorHit && i < allObs.length; i++) {
        const dist = Math.abs(
          new Date(allObs[i].timestamp).getTime() - anchorTime,
        );
        if (dist < minDist) {
          minDist = dist;
          anchorIdx = i;
        }
      }

      const startIdx = Math.max(0, anchorIdx - before);
      const endIdx = Math.min(allObs.length - 1, anchorIdx + after);
      const entries: TimelineEntry[] = [];

      for (let i = startIdx; i <= endIdx; i++) {
        const obs = allObs[i];
        const { sid, ...observation } = obs;
        entries.push({
          observation: withoutObservationSource(observation),
          sessionId: sid,
          relativePosition: i - anchorIdx,
        });
      }

      if (data.trackAccess !== false) void recordAccessBatch(
        kv,
        entries.map((e) => e.observation.id),
      );

      logger.info("Timeline retrieved", {
        anchor: data.anchor,
        entries: entries.length,
      });
      return { entries, anchorIndex: anchorIdx - startIdx };
    },
  );
}

async function findByKeyword(
  kv: StateKV,
  keyword: string,
  project?: string,
  options?: RecallOptions,
) {
  const sessions = await kv.list<Session>(KV.sessions);
  const filtered = project
    ? sessions.filter((s) => s.project === project)
    : sessions;

  const visible = await recallVisibility(kv);
  const lower = keyword.toLowerCase();
  const matches: Array<{ sid: string; id: string; timestamp: string }> = [];

  for (const session of filtered) {
    const observations = await kv.list<CompressedObservation>(
      KV.observations(session.id),
    );
    for (const obs of observations) {
      if (!obs.title || !obs.timestamp || !matchesRecall(obs, options) || (visible && !await visible(obs, session.id))) continue;
      if (
        obs.title?.toLowerCase().includes(lower) ||
        obs.narrative?.toLowerCase().includes(lower) ||
        obs.concepts?.some((c) => c.toLowerCase().includes(lower)) ||
        (obs.turnText && await readTurnText(kv, obs).then(text => text.toLowerCase().includes(lower), () => false))
      ) {
        matches.push({ sid: session.id, id: obs.id, timestamp: obs.timestamp });
      }
    }
  }

  return matches.sort(
    (a, b) => new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime(),
  );
}
