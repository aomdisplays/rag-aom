from fastapi import FastAPI  # 导入FastAPI框架

from app.middleware.auth_middleware import api_middleware
from app.routers.query import router as query_router  # 导入问答路由
from app.routers.kb_router import router as admin_kb_router  # 导入知识库管理路由

app = FastAPI(title="ChatGPT+RAG Private knowledge base", version="0.1.0")  # 创建FastAPI应用并设置标题与版本

app.middleware("http")(api_middleware)

@app.get("/")  # 定义根路径GET接口
async def root():  # 定义处理函数
    return {"message": "RAG service is running"}  # 返回服务状态信息

# 挂载业务路由
app.include_router(query_router)  # 注册/query相关路由
app.include_router(admin_kb_router)  # 注册/admin/kb相关路由


