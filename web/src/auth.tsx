// 登录态（SPEC §4.4 / §6.4）：前端只做展示与路由隐藏，后端强制校验。
// - 生产：OIDC Authorization Code + PKCE（VITE_OIDC_ISSUER / VITE_OIDC_CLIENT_ID）
// - 开发：POST /v1/dev/token 签发本地 JWT
import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { uuid } from "./uuid";

export interface Claims { sub: string; tenant: string; roles: string[]; tenants: string[]; exp?: number }
interface State { token: string | null; claims: Claims | null; activeTenant: string | null }

const KEY = "bp.auth";

function decode(token: string): Claims | null {
  try {
    const payload = JSON.parse(atob(token.split(".")[1].replace(/-/g, "+").replace(/_/g, "/")));
    return { sub: payload.sub, tenant: payload.tenant, roles: payload.roles ?? payload.realm_access?.roles ?? [],
             tenants: payload.tenants ?? [payload.tenant], exp: payload.exp };
  } catch {
    return null;
  }
}

function load(): State {
  const raw = localStorage.getItem(KEY);
  if (!raw) return { token: null, claims: null, activeTenant: null };
  const s = JSON.parse(raw) as State;
  if (s.claims?.exp && s.claims.exp * 1000 < Date.now()) return { token: null, claims: null, activeTenant: null };
  return s;
}

type Listener = (s: State) => void;
let state: State = load();
const listeners = new Set<Listener>();

export const authStore = {
  get: () => state,
  set(next: State) {
    state = next;
    localStorage.setItem(KEY, JSON.stringify(next));
    listeners.forEach((l) => l(state));
  },
  login(token: string) {
    const claims = decode(token);
    authStore.set({ token, claims, activeTenant: claims?.tenant ?? null });
  },
  logout() {
    localStorage.removeItem(KEY);
    state = { token: null, claims: null, activeTenant: null };
    listeners.forEach((l) => l(state));
  },
  switchTenant(t: string) {
    authStore.set({ ...state, activeTenant: t });
  },
  subscribe(l: Listener) {
    listeners.add(l);
    return () => listeners.delete(l);
  },
};

const Ctx = createContext<State>(state);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [s, setS] = useState(state);
  useEffect(() => {
    const off = authStore.subscribe(setS);
    return () => {
      off();
    };
  }, []);
  return <Ctx.Provider value={s}>{children}</Ctx.Provider>;
}

export const useAuth = () => useContext(Ctx);
export const hasRole = (claims: Claims | null, ...roles: string[]) => !!claims?.roles.some((r) => roles.includes(r));

// ---------------------------------------------------------------- OIDC + PKCE
const issuer = import.meta.env.VITE_OIDC_ISSUER as string | undefined;
const clientId = import.meta.env.VITE_OIDC_CLIENT_ID as string | undefined;
export const oidcEnabled = Boolean(issuer && clientId);

function b64url(buf: ArrayBuffer): string {
  return btoa(String.fromCharCode(...new Uint8Array(buf))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export async function startOidcLogin(): Promise<void> {
  const verifier = b64url(crypto.getRandomValues(new Uint8Array(32)).buffer);
  const challenge = b64url(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier)));
  const st = uuid();
  sessionStorage.setItem("bp.pkce", JSON.stringify({ verifier, state: st }));
  const conf = await (await fetch(`${issuer}/.well-known/openid-configuration`)).json();
  const url = new URL(conf.authorization_endpoint);
  url.search = new URLSearchParams({ response_type: "code", client_id: clientId!, scope: "openid profile",
    redirect_uri: `${location.origin}/login/callback`, code_challenge: challenge, code_challenge_method: "S256",
    state: st }).toString();
  location.assign(url.toString());
}

export async function finishOidcLogin(params: URLSearchParams): Promise<void> {
  const saved = JSON.parse(sessionStorage.getItem("bp.pkce") ?? "{}");
  if (!saved.state || saved.state !== params.get("state")) throw new Error("state mismatch");
  const conf = await (await fetch(`${issuer}/.well-known/openid-configuration`)).json();
  const res = await fetch(conf.token_endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ grant_type: "authorization_code", code: params.get("code") ?? "", client_id: clientId!,
      redirect_uri: `${location.origin}/login/callback`, code_verifier: saved.verifier }),
  });
  if (!res.ok) throw new Error("token exchange failed");
  sessionStorage.removeItem("bp.pkce");
  authStore.login((await res.json()).access_token);
}
