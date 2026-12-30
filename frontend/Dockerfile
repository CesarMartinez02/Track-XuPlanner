# syntax=docker/dockerfile:1

# ==============================================================================
# Stage 1 — Static SPA Builder (zero secrets embedded in bundle: `RSEC-12`)
# ==============================================================================
FROM node:22-alpine AS builder

WORKDIR /build

COPY package*.json ./
RUN npm install

COPY index.html tsconfig.json vite.config.ts ./
COPY src ./src

RUN npm run build

# ==============================================================================
# Stage 2 — Unprivileged Non-Root Nginx Runtime (`RSEC-11`, UID 101)
# ==============================================================================
FROM nginxinc/nginx-unprivileged:1.27-alpine AS runtime

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /build/dist /usr/share/nginx/html

USER 101

EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD ["wget", "-qO-", "http://127.0.0.1:3000/"]
