FROM node:22-bookworm-slim

RUN npm install --global pnpm@10.15.1 \
    && mkdir -p /app && chown node:node /app
WORKDIR /app
USER node
ENV NEXT_TELEMETRY_DISABLED=1
ARG NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8001/api/v1
ENV NEXT_PUBLIC_API_BASE_URL=${NEXT_PUBLIC_API_BASE_URL}

COPY --chown=node:node package.json pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile
COPY --chown=node:node . .
RUN pnpm run build

EXPOSE 3000
CMD ["pnpm", "start", "--hostname", "0.0.0.0"]
