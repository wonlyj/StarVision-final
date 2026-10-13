# 第三方软件、模型与数据集说明

StarVision 由自研编排、接口、训练、评测与可视化代码以及若干开源组件构成。使用或再分发本项目时，应同时遵守本项目许可证、各依赖软件许可证、基础模型许可证和数据集许可。

## 主要软件依赖

运行依赖以根目录 `requirements.txt` 为准，主要包括 PyTorch、Transformers、PEFT、FastAPI、Uvicorn、NumPy、Pillow、OpenCV、scikit-learn、SciPy、safetensors 与相关评测库。前端依赖以 `frontend/package-lock.json` 为准，主要包括 React、TypeScript、Vite 及其生态组件。每个依赖的版权和许可条款由其发布方提供。

## 基础模型

多模态生成模块使用 Qwen2-VL-2B-Instruct。模型文件在独立模型包中提供，并保留原始 `LICENSE`、`NOTICE`、配置和处理器文件。使用者应遵守模型发布方的许可与可接受使用要求。

## 遥感数据集

训练与评测代码支持 LEVIR-MCI、VRSBench、NWPU-RESISC45、ISPRS Potsdam、MME-Real-RS、XLRS-Bench-lite 以及 RSCC/EBD、xBD 等数据。项目不再分发受原始许可限制的数据集；使用者须从官方或获授权来源取得数据，并遵守学术引用、用途和再分发限制。

## 许可证核验

本说明用于集中提示依赖关系，不替代任何第三方许可证原文。若本说明与第三方许可证存在差异，以第三方许可证原文为准。用于交付模型文件时，应同时保留模型包中的许可证、来源说明和 `SHA256SUMS.txt`。
