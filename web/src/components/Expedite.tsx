// 申请加急：提交后由管理员 / SRE 审批；只有资源不足时才会暂停其他低优任务（C-21）
import { useState } from "react";
import { Alert, Button, Form, Input, Modal, message } from "antd";
import { ThunderboltOutlined } from "@ant-design/icons";
import { useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { describeError } from "../api/errors";

export function ExpediteButton({ kind, id, size = "small", type = "link", disabled }:
  { kind: "job" | "training_job"; id: string; size?: "small" | "middle"; type?: "link" | "default" | "primary"; disabled?: boolean }) {
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const qc = useQueryClient();
  async function submit(v: { reason: string }) {
    setBusy(true);
    try {
      await api.POST("/v1/preemptions", { body: { target_kind: kind, target_id: id, reason: v.reason } });
      message.success("已提交加急申请，等待管理员审批");
      setOpen(false);
      qc.invalidateQueries({ queryKey: ["preemptions"] });
    } catch (e) {
      message.error(describeError(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <Button size={size} type={type} icon={<ThunderboltOutlined />} disabled={disabled} onClick={() => setOpen(true)}>申请加急</Button>
      <Modal open={open} title="申请加急" footer={null} onCancel={() => setOpen(false)} destroyOnClose>
        <Alert type="info" showIcon style={{ marginBottom: 16 }} message="审批通过后任务提升为最高优先级"
          description={kind === "job"
            ? "资源充足时只是插队到最前；资源不足时会暂停一个更低优先级的运行中任务（它的已完成页会保留，稍后自动继续）。"
            : "若训练正在排队等 GPU，当前低优先级训练会先保存 checkpoint 再让出；受每作业抢占次数上限约束。"} />
        <Form layout="vertical" onFinish={submit}>
          <Form.Item name="reason" label="加急理由" rules={[{ required: true, min: 4, message: "请说明业务原因（至少 4 个字）" }]}>
            <Input.TextArea rows={3} placeholder="例如：客户今天 18:00 前需要结果" maxLength={1000} showCount />
          </Form.Item>
          <Button type="primary" htmlType="submit" loading={busy} block>提交申请</Button>
        </Form>
      </Modal>
    </>
  );
}
