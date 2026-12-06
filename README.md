# 万事皆可图表化 (AI 知识可视化生成器)

本项目为知乎 AI Works 黑客松参赛作品。

##  项目结构
- `frontend/`：前端源码，包含 `index.html`、`style.css` 及图片资源。
- `main.py`：FastAPI 后端服务源码。
- `requirements.txt`：Python 依赖清单。

##  核心技术栈
- **前端**：原生 HTML / CSS / JavaScript，原生纯 CSS 绘制无限层级双向发散思维导图，无第三方图表库依赖。
- **后端**：Python 3 + FastAPI，基于 Pydantic 进行严格的数据校验。
- **AI 能力**：调用知乎搜索 API 与知乎直答大模型 (`zhida-fast-1p5`)，采用 RAG (检索增强生成) 架构。
- **数据隔离**：基于 HTTP 请求头 (`x-client-id`) 实现用户任务与历史记录的完全隔离。

## 🔗 在线体验地址
[点击这里体验在线 Demo](https://www.zhihu.com/project/detail/180812)

##  开发者
- 前端 & 交互：[陈梓沣]
- 后端 & 算法：[莫梓霖]
