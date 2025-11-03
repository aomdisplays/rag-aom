# auth_middleware.py
from fastapi import Request, HTTPException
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

# 简单内存限流: {ip: [timestamp1, timestamp2, ...]}
RATE_LIMIT = 10         # 每分钟允许请求次数
RATE_PERIOD = 60        # 秒
REDIS_URL = settings.redis_url

# -----------------------------
# 初始化 Redis 客户端
# -----------------------------
redis = None
async def get_redis():
    global redis
    if not redis:
        redis = await Redis.from_url(REDIS_URL, decode_responses=True)
    return redis


async def api_middleware(request: Request, call_next):
    # 1️⃣ 校验 API Key
    api_key = request.headers.get(HEADER_NAME)
    if not api_key or api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")

    # 2️⃣ 校验 Origin
    origin = request.headers.get("origin")
    # if origin not in ALLOWED_ORIGINS:
    #     raise HTTPException(status_code=403, detail="Forbidden origin")

    # 3️⃣ 限流（基于 IP）
    x_real_ip = request.headers.get("X-Real-IP")
    x_forwarded_for = request.headers.get("X-Forwarded-For")
    if x_forwarded_for:
        client_ip = x_forwarded_for.split(",")[0].strip()
    elif x_real_ip:
        client_ip = x_real_ip.strip()
    else:
        client_ip = request.client.host

    redis_client = await get_redis()
    key = f"ratelimit:{client_ip}"

    count = await redis_client.incr(key)
    if count == 1:
        # 第一次请求，设置过期时间
        await redis_client.expire(key, RATE_PERIOD)
    elif count > RATE_LIMIT:
        retry_after = await redis_client.ttl(key)
        return JSONResponse(
            status_code=429,
            content={
                "detail": f"Rate limit exceeded: {RATE_LIMIT} requests per {RATE_PERIOD} seconds",
                "retry_after": retry_after
            }
        )

    # 4️⃣ 继续执行请求
    response = await call_next(request)
    return response
