import { useQuery } from "@tanstack/react-query";
import { api } from "./api/client";
import type { TaskInfo } from "./api/views";

export function useTasks() {
  return useQuery({
    queryKey: ["tasks"],
    queryFn: async () => ((await api.GET("/v1/tasks")).data as { items: TaskInfo[] }).items,
    staleTime: 60_000,
  });
}

export function useTask(name: string | undefined) {
  const q = useTasks();
  return { ...q, data: q.data?.find((t) => t.name === name) };
}
