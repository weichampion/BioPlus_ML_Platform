// 开发环境里的文件（C-34）：经平台后端访问 Pod 的 Jupyter contents 接口
import { rawFetch } from "../api/client";

export interface FileEntry { name: string; path: string; type: "directory" | "file" | "notebook"; size: number | null; last_modified: string; format?: string | null; content?: unknown }

export const enc = (path: string) => path.split("/").map(encodeURIComponent).join("/");
export async function jupyter<T>(ws: string, path: string, method = "GET", body?: unknown): Promise<T> {
  const r = await rawFetch(`/v1/workspaces/${ws}/jupyter/${path}`, { method, body: body === undefined ? undefined : JSON.stringify(body),
    headers: body === undefined ? {} : { "Content-Type": "application/json" } });
  return (r.status === 204 ? undefined : await r.json()) as T;
}
const at = (path: string) => `contents${path ? `/${enc(path)}` : ""}`;

export const files = {
  stat: (ws: string, path: string) => jupyter<FileEntry>(ws, `${at(path)}?content=0`),
  list: async (ws: string, dir: string) => (await jupyter<FileEntry>(ws, `${at(dir)}?type=directory&content=1`)).content as FileEntry[],
  read: (ws: string, path: string, as: "text" | "base64" | "notebook") =>
    jupyter<FileEntry>(ws, `${at(path)}?content=1&${as === "notebook" ? "type=notebook" : `type=file&format=${as}`}`),
  write: (ws: string, path: string, type: "file" | "notebook", format: "text" | "base64" | "json", content: unknown) =>
    jupyter<FileEntry>(ws, at(path), "PUT", { type, format, content }),
  rename: (ws: string, path: string, to: string) => jupyter<FileEntry>(ws, at(path), "PATCH", { path: to }),
  remove: (ws: string, path: string) => jupyter<void>(ws, at(path), "DELETE"),
};
export const join = (dir: string, name: string) => (dir ? `${dir}/${name}` : name);
export const isNotebook = (path: string) => path.endsWith(".ipynb");
