import { useQuery } from "@tanstack/react-query";
import { api } from "./api/client";
import type { DatasetRow, ModelRoute, MyQueueV2, TaskInfo, TrainingJob } from "./api/views";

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

// ---- 工作台共用查询（C-23）

export function useMyQueue() {
  return useQuery({ queryKey: ["my-queue"], refetchInterval: 5000,
    queryFn: async () => (await api.GET("/v1/queue")).data as MyQueueV2 });
}

export function useModels() {
  return useQuery({ queryKey: ["models"], refetchInterval: 15_000,
    queryFn: async () => ((await api.GET("/v1/models")).data as { models: ModelRoute[] }).models });
}

export function useTrainingJobs(enabled = true) {
  return useQuery({ enabled, queryKey: ["training-jobs"], refetchInterval: 10_000,
    queryFn: async () => ((await api.GET("/v1/training-jobs", { params: { query: { limit: 50 } } })).data as { items: TrainingJob[] }).items });
}

export function useDatasets(enabled = true) {
  return useQuery({ enabled, queryKey: ["datasets"], refetchInterval: 15_000,
    queryFn: async () => ((await api.GET("/v1/datasets")).data as { items: DatasetRow[] }).items });
}
