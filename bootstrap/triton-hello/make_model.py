#!/usr/bin/env python3
"""生成一个最小 ONNX 模型（Add），用于验证 Triton/GPU 是否工作。"""
import os
import numpy as np
import onnx
from onnx import helper, TensorProto

OUT = os.path.join(os.path.dirname(__file__), "model_repository", "hello_add", "1")
os.makedirs(OUT, exist_ok=True)

a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [4])
b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [4])
c = helper.make_tensor_value_info("c", TensorProto.FLOAT, [4])

node = helper.make_node("Add", ["a", "b"], ["c"], name="add")
graph = helper.make_graph([node], "hello_add", [a, b], [c])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, os.path.join(OUT, "model.onnx"))
print("wrote", os.path.join(OUT, "model.onnx"))
