# auth_middleware.py
import time
import logging

from fastapi import Request
from starlette.responses import JSONResponse
from redis.asyncio import Redis

from app.config import settings

API_KEY = settings.api_key
HEADER_NAME = "X-RAG-API-Key"

# 允许访问的前端来源
ALLOWED_ORIGINS = [
    "https://www.aomdisplays.com",
    "https://dev.aomdisplays.com"
]

RATE_LIMIT = 10         # 每分钟允许请求次数
RATE_PERIOD = 60        # 秒
REDIS_URL = settings.redis_url

# 初始化 Redis 客户端
redis: Redis | None = None
logger = logging.getLogger("rag_aom.middleware.auth")

async def get_redis() -> Redis:
    global redis
    if not redis:
        redis = await Redis.from_url(REDIS_URL, decode_responses=True)
    return redis


async def api_middleware(request: Request, call_next):
    # 1️⃣ 校验 API Key
    api_key = request.headers.get(HEADER_NAME)
    if not api_key or api_key != API_KEY:
        return JSONResponse(
            status_code=401,
            content={"detail": "Invalid or missing API key"}
        )

    # 2️⃣ 校验 Origin
    origin = request.headers.get("origin")
    # 如果 origin 存在，进行前缀匹配校验
    if origin:
        allowed = any(origin.startswith(allowed_prefix) for allowed_prefix in ALLOWED_ORIGINS)
        if not allowed:
            logger.warning(f"Forbidden origin: {origin}")
            return JSONResponse(
                status_code=403,
                content={"detail": f"Forbidden origin: {origin}"}
            )
    else:
        logger.warning("No origin header")
        return JSONResponse(
            status_code=403,
            content={"detail": "Forbidden origin: None"}
        )


    # 3️⃣ 限流（基于 IP）
    client_ip = get_client_ip(request)
    redis_client = await get_redis()
    key = f"ratelimit:{client_ip}"

    # 使用 Lua 保证 incr + expire 原子执行
    lua_script = """
    local key = KEYS[1]
    local limit = tonumber(ARGV[1])
    local ttl = tonumber(ARGV[2])
    local count = redis.call('INCR', key)
    if count == 1 then
        redis.call('EXPIRE', key, ttl)
    end
    return count
    """

    try:
        count = await redis_client.eval(lua_script, 1, key, RATE_LIMIT, RATE_PERIOD)
    except Exception as e:
        logger.error(f"redis error: {e}")
        count = 1

    if int(count) > RATE_LIMIT:
        logger.warning(f"Rate limit exceeded: {client_ip}")
        return JSONResponse(
            status_code=429,
            content={
                "detail": "rate_limit_exceeded"
            }
        )

    # 4️⃣ 执行主请求
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start

    # 统一响应头：返回限流信息和执行时间
    response.headers["X-RateLimit-Limit"] = str(RATE_LIMIT)
    response.headers["X-RateLimit-Remaining"] = str(max(0, RATE_LIMIT - int(count)))
    response.headers["X-RateLimit-Reset"] = str(await redis_client.ttl(key))
    response.headers["X-Response-Time"] = f"{duration:.3f}s"

    return response

# 获取客户端真实 IP
def get_client_ip(request: Request) -> str:
    x_forwarded_for = request.headers.get("X-Forwarded-For")
    if x_forwarded_for:
        # 可能是多层代理，取第一个
        return x_forwarded_for.split(",")[0].strip()
    x_real_ip = request.headers.get("X-Real-IP")
    if x_real_ip:
        return x_real_ip.strip()
    return request.client.host or "unknown"