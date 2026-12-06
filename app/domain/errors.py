"""Errors every service raises; adapters (MCP, API) map them to structured error results."""


class ServiceError(Exception):
    code = "error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InvalidArgument(ServiceError):
    code = "invalid_argument"


class NotFound(ServiceError):
    """Also used for things the caller may not see: existence is not revealed."""

    code = "not_found"


class PermissionDenied(ServiceError):
    code = "permission_denied"


class ApprovalError(ServiceError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class UpstreamError(ServiceError):
    code = "upstream_error"
