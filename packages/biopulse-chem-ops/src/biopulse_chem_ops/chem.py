"""SMILES 规范化 / InChIKey / 合法性 / Tanimoto（SPEC §8.6 / §10.3）。

RDKit 未安装时退化为"未知合法性"，调用方必须把 valid=None 视为不合法，不得当作通过。
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

try:  # pragma: no cover - 取决于环境
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    HAVE_RDKIT = True
    RDKIT_VERSION = __import__("rdkit").__version__
except ImportError:  # pragma: no cover
    HAVE_RDKIT = False
    RDKIT_VERSION = None


@dataclass(frozen=True)
class ChemResult:
    smiles: str
    canonical: str | None
    inchikey: str | None
    valid: bool | None
    error: str | None = None

    def as_dict(self) -> dict:
        return {"smiles": self.smiles, "smiles_canonical": self.canonical, "inchikey": self.inchikey,
                "valid": bool(self.valid), "error": self.error}


@functools.lru_cache(maxsize=100_000)
def analyze_smiles(smiles: str) -> ChemResult:
    """规范化 + InChIKey；LRU 缓存对应 SPEC §10.4 的 smiles→inchikey 缓存（进程内层）。"""
    if not HAVE_RDKIT:
        return ChemResult(smiles, None, None, None, "rdkit_unavailable")
    if not smiles or len(smiles) > 2048:
        return ChemResult(smiles, None, None, False, "empty_or_too_long")
    mol = Chem.MolFromSmiles(smiles, sanitize=True)
    if mol is None:
        return ChemResult(smiles, None, None, False, "rdkit_parse_failed")
    canonical = Chem.MolToSmiles(mol, canonical=True)
    try:
        inchikey = Chem.MolToInchiKey(mol) or None
    except Exception:  # noqa: BLE001 - RDKit 抛各种异常
        inchikey = None
    return ChemResult(smiles, canonical, inchikey, True, None if inchikey else "inchikey_failed")


def murcko_scaffold(smiles: str) -> str | None:
    """scaffold 切分的分组键（SPEC §3.1 data.groupKey=scaffold_hash）。"""
    if not HAVE_RDKIT:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def tanimoto(a: str, b: str) -> float | None:
    if not HAVE_RDKIT:
        return None
    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    if ma is None or mb is None:
        return 0.0
    fa = AllChem.GetMorganFingerprintAsBitVect(ma, 2, nBits=2048)
    fb = AllChem.GetMorganFingerprintAsBitVect(mb, 2, nBits=2048)
    return float(DataStructs.TanimotoSimilarity(fa, fb))


def to_molblock(smiles: str) -> str | None:
    """导出 SDF 用（FR-API-03）。"""
    if not HAVE_RDKIT:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    AllChem.Compute2DCoords(mol)
    return Chem.MolToMolBlock(mol)
