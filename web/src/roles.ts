// 界面角色（SPEC §17.7 C-23）：两类用户、两个入口。只影响展示与路由，后端仍按 RBAC 强制校验。
// - 生物工程师 · 工作台：viewer / annotator / ml-engineer（业务用户 + ML 工程师 + 复核员）
// - 管理员 · 运维控制台：admin / sre
import { hasRole, type Claims } from "./auth";

export const isOperator = (c: Claims | null) => hasRole(c, "admin", "sre");
export const canTrain = (c: Claims | null) => hasRole(c, "ml-engineer", "admin");
export const canReview = (c: Claims | null) => hasRole(c, "annotator", "ml-engineer", "admin");
export const canRelease = (c: Claims | null) => hasRole(c, "ml-engineer", "admin", "sre");

/** 登录后的落地页：管理员 / SRE 进运维控制台，其他人进工作台。 */
export const landing = (c: Claims | null) => (isOperator(c) ? "/admin" : "/home");

const TYPE_LABEL: Record<string, string> = {
  ocsr: "分子结构识别", image_classification: "图像分类", detection: "目标检测", segmentation: "图像分割",
  retrieval: "向量检索", tabular: "表格预测",
};
export const taskTypeLabel = (t: string) => TYPE_LABEL[t] ?? t;
