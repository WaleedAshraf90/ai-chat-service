
import logging
import json
import time
from typing import Callable
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

class JsonFormatter(logging.Formatter):
    def format(self, record):
        log_record = {
            'level': record.levelname,
            'time': self.formatTime(record, datefmt='%Y-%m-%dT%H:%M:%S%z'),
            'message': record.getMessage(),
            'name': record.name,
        }
        if hasattr(record, 'extra'):
            log_record.update(record.extra)
        return json.dumps(log_record)

def setup_logging(level=logging.INFO):
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers = [handler]

class RequestLogMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Callable):
        start = time.perf_counter()
        response = None
        try:
            response = await call_next(request)
            latency_ms = int((time.perf_counter() - start) * 1000)
            logging.info('request', extra={'extra': {
                'path': request.url.path,
                'method': request.method,
                'status_code': response.status_code,
                'latency_ms': latency_ms
            }})
            return response
        except Exception as e:
            latency_ms = int((time.perf_counter() - start) * 1000)
            logging.exception('error', extra={'extra': {
                'path': request.url.path,
                'method': request.method,
                'error': str(e),
                'latency_ms': latency_ms
            }})
            raise
