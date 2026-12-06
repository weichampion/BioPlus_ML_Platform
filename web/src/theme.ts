import type { ThemeConfig } from "antd";

// 统一视觉：品牌主色 + 圆角 + 紧凑卡片；侧边栏深色
export const theme: ThemeConfig = {
  token: {
    colorPrimary: "#2f54eb",
    colorInfo: "#2f54eb",
    colorSuccess: "#22a06b",
    colorWarning: "#e8a33d",
    colorError: "#e5484d",
    borderRadius: 8,
    fontSize: 14,
    colorBgLayout: "#f4f6fb",
  },
  components: {
    Layout: { siderBg: "#0f1b3d", headerBg: "#ffffff", headerHeight: 56, headerPadding: "0 20px" },
    Menu: { darkItemBg: "#0f1b3d", darkSubMenuItemBg: "#0b1530", darkItemSelectedBg: "#2f54eb" },
    Card: { headerFontSize: 15 },
    Table: { headerBg: "#f7f8fc" },
  },
};
