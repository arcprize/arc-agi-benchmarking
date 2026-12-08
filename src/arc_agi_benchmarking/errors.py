from botocore.exceptions import (
    ClientError,
    NoCredentialsError,
    NoRegionError,
    ParamValidationError,
    PartialCredentialsError,
)


class TokenMismatchError(Exception):
    """Raised when token counts do not add up correctly."""

    pass


class PermanentProviderError(ValueError):
    """A provider configuration cannot be repaired by retrying a prediction."""


def is_permanent_provider_error(error: Exception) -> bool:
    """Keep AWS auth/configuration outages out of scored Bedrock submissions."""
    if isinstance(
        error,
        (
            PermanentProviderError,
            NoCredentialsError,
            NoRegionError,
            PartialCredentialsError,
            ParamValidationError,
        ),
    ):
        return True
    if isinstance(error, ClientError):
        code = error.response["Error"]["Code"]
        if code in {
            "ThrottlingException",
            "ModelTimeoutException",
            "ModelNotReadyException",
        }:
            return False
        return code in {
            "AccessDeniedException",
            "ValidationException",
            "ResourceNotFoundException",
            "UnrecognizedClientException",
        } or error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") in {
            400,
            401,
            403,
            404,
            422,
        }
    return False
