/**
 * Ephemeral in-memory Bring-Your-Own-Key (BYOK) holder (`RF-17`, `RSEC-12`).
 *
 * Security invariants:
 * - Lives strictly inside a module-private JS closure for the active browser tab only.
 * - NEVER touches `localStorage`, `sessionStorage`, `IndexedDB`, cookies, or URL parameters.
 * - Public subscribers only receive a boolean (`hasByokKey`), never the raw secret value;
 *   only the internal API client reads the header value for outbound FastAPI requests.
 */

type Listener = () => void;

export const BYOK_HEADER_NAME = "X-Gemini-Api-Key";

let ephemeralApiKey: string | null = null;
const listeners = new Set<Listener>();

function notifyListeners(): void {
  for (const listener of listeners) {
    listener();
  }
}

export function setEphemeralByokKey(rawValue: string): void {
  const trimmed = rawValue.trim();
  ephemeralApiKey = trimmed.length > 0 ? trimmed : null;
  notifyListeners();
}

export function clearEphemeralByokKey(): void {
  ephemeralApiKey = null;
  notifyListeners();
}

export function hasEphemeralByokKey(): boolean {
  return ephemeralApiKey !== null && ephemeralApiKey.length > 0;
}

/**
 * Internal reader used exclusively by `api/client.ts` to attach `X-Gemini-Api-Key`.
 */
export function readByokHeaderForRequest(): string | null {
  return ephemeralApiKey;
}

export function subscribeByokState(listener: Listener): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}
