FROM golang:1.23-alpine AS builder

WORKDIR /src
COPY go.mod main.go ./
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /out/epp .

FROM gcr.io/distroless/static-debian12:nonroot

COPY --from=builder /out/epp /epp
USER nonroot:nonroot
EXPOSE 9002
ENTRYPOINT ["/epp"]
