"""
智能简历筛选系统 - FastAPI 应用入口
"""
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
import uvicorn

# 创建 FastAPI 应用
app = FastAPI(
    title="智能简历筛选系统 API",
    description="基于 EasyAgent ReAct 智能体的简历筛选系统",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS 配置（允许所有来源，生产环境应限制）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境替换为前端域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 全局异常处理
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """请求参数校验异常处理"""
    return JSONResponse(
        status_code=400,
        content={
            "code": 400,
            "msg": "请求参数校验失败",
            "data": {"errors": exc.errors()}
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """通用异常处理"""
    from core.exceptions import (
        ResumeScreeningException,
        LLMException,
        ToolException,
        AgentException,
        ConfigException
    )
    
    if isinstance(exc, ResumeScreeningException):
        return JSONResponse(
            status_code=500,
            content={
                "code": 500,
                "msg": str(exc.detail),
                "data": None
            }
        )
    elif isinstance(exc, LLMException):
        return JSONResponse(
            status_code=500,
            content={
                "code": 500,
                "msg": f"LLM 调用失败：{str(exc.detail)}",
                "data": None
            }
        )
    elif isinstance(exc, ToolException):
        return JSONResponse(
            status_code=400,
            content={
                "code": 400,
                "msg": f"工具执行失败：{str(exc.detail)}",
                "data": None
            }
        )
    elif isinstance(exc, AgentException):
        return JSONResponse(
            status_code=500,
            content={
                "code": 500,
                "msg": f"智能体执行失败：{str(exc.detail)}",
                "data": None
            }
        )
    elif isinstance(exc, ConfigException):
        return JSONResponse(
            status_code=400,
            content={
                "code": 400,
                "msg": f"配置错误：{str(exc.detail)}",
                "data": None
            }
        )
    else:
        return JSONResponse(
            status_code=500,
            content={
                "code": 500,
                "msg": f"服务器内部错误：{str(exc)}",
                "data": None
            }
        )


# 注册路由
from api.routes import screening, candidates, contact

app.include_router(screening.router)
app.include_router(candidates.router)
app.include_router(contact.router)


# 健康检查接口
@app.get("/health", tags=["健康检查"])
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "message": "智能简历筛选系统运行正常"
    }


# 根路径
@app.get("/", tags=["根路径"])
async def root():
    """根路径"""
    return {
        "name": "智能简历筛选系统 API",
        "version": "1.0.0",
        "docs": "/docs",
        "redoc": "/redoc"
    }


if __name__ == "__main__":
    # 启动服务
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
