# docker run -d `
#   --name rag-redis `
#   --restart unless-stopped `
#   -p 6379:6379 `
#   -v rag_redis_data:/data `
#   redis:7-alpine `
#   redis-server --appendonly yes


# the  verify it with -
# docker exec rag-redis redis-cli ping
# Output should be - "PONG"
