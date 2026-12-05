// 分子渲染（FR-WEB-05：RDKit.js WASM，与后端 RDKit 同源；版本在 package.json 钉死）
import { useEffect, useState } from "react";
import { Space, Tag, Typography } from "antd";
import type { RDKitLoader, RDKitModule } from "@rdkit/rdkit";
import wasmUrl from "@rdkit/rdkit/dist/RDKit_minimal.wasm?url";

let rdkit: Promise<RDKitModule> | null = null;

export function loadRDKit(): Promise<RDKitModule> {
  if (!rdkit) {
    rdkit = import("@rdkit/rdkit").then((m) => {
      const init = ((m as unknown as { default?: RDKitLoader }).default ?? (m as unknown as RDKitLoader));
      return init({ locateFile: () => wasmUrl });
    });
  }
  return rdkit;
}

export function useRDKit(): RDKitModule | null {
  const [mod, setMod] = useState<RDKitModule | null>(null);
  useEffect(() => {
    let alive = true;
    loadRDKit().then((m) => alive && setMod(m)).catch(() => setMod(null));
    return () => {
      alive = false;
    };
  }, []);
  return mod;
}

export interface Check { valid: boolean; svg: string | null; canonical: string | null }

export function checkSmiles(mod: RDKitModule | null, smiles: string, size = 220): Check {
  if (!mod || !smiles) return { valid: false, svg: null, canonical: null };
  const mol = mod.get_mol(smiles);
  if (!mol) return { valid: false, svg: null, canonical: null };
  try {
    const ok = mol.is_valid();
    return { valid: ok, svg: ok ? mol.get_svg(size, size * 0.75) : null, canonical: ok ? mol.get_smiles() : null };
  } finally {
    mol.delete();
  }
}

export function MoleculeCard({ smiles, inchikey, confidence, valid, size = 220 }:
  { smiles: string; inchikey?: string | null; confidence?: number; valid?: boolean; size?: number }) {
  const mod = useRDKit();
  const c = checkSmiles(mod, smiles, size);
  return (
    <Space direction="vertical" size={4} style={{ width: size }}>
      {c.svg ? (
        <div style={{ background: "#fff", border: "1px solid #eee" }} dangerouslySetInnerHTML={{ __html: c.svg }} />
      ) : (
        <div style={{ height: size * 0.75, display: "grid", placeItems: "center", border: "1px dashed #ddd" }}>
          {mod ? "无法渲染该结构" : "加载 RDKit…"}
        </div>
      )}
      <Typography.Text code copyable style={{ wordBreak: "break-all" }}>{smiles}</Typography.Text>
      {inchikey && <Typography.Text type="secondary" style={{ fontSize: 12 }}>{inchikey}</Typography.Text>}
      <Space size={4}>
        {confidence !== undefined && <Tag color={confidence >= 0.85 ? "green" : "orange"}>{(confidence * 100).toFixed(1)}%</Tag>}
        {valid !== undefined && <Tag color={valid ? "blue" : "red"}>{valid ? "RDKit 合法" : "非法结构"}</Tag>}
      </Space>
    </Space>
  );
}
