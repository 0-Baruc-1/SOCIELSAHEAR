# SOCIELSA Hear — frontend (React + Vite), served by nginx.
# Build context is ./frontend. The audiogram digitizer's ONNX models and the
# onnxruntime-web WASM files live under public/ and are baked into the image.

# --- Build stage ---
FROM node:22-alpine AS build
WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY . .

# Backend URL baked at build time (Vite inlines import.meta.env.VITE_API_URL).
# The browser (on the host) reaches the backend at this URL; the default matches
# the published backend port in docker-compose.
ARG VITE_API_URL=http://localhost:8000
ENV VITE_API_URL=$VITE_API_URL

RUN npm run build

# --- Serve stage ---
FROM nginx:alpine
COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
