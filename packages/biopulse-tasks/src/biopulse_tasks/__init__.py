"""biopulse-tasks：多任务抽象（SPEC §3）。

- `TaskSpec`：任务声明（FR-TASK-01/04）；
- `protocols`：六个插件接口（FR-TASK-05）+ 在线编排扩展点 `ServingPipeline`；
- `registry`：插件注册与发现（FR-TASK-06 第 5 步）。
"""

from .registry import TaskPlugin, get_plugin, list_plugins, register_plugin
from .spec import TaskSpec, load_taskspec, load_taskspec_dir

__all__ = [
    "TaskPlugin", "TaskSpec", "get_plugin", "list_plugins", "load_taskspec", "load_taskspec_dir",
    "register_plugin",
]
