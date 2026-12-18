
class EdgeDocumentAIError(Exception):
    pass


class ComponentNotFoundError(EdgeDocumentAIError):
    pass


class ConfigurationNotFoundError(EdgeDocumentAIError):
    pass


class ModelExecutionError(EdgeDocumentAIError):
    pass


class InvalidModelOutputError(EdgeDocumentAIError):
    pass


class InvalidInputError(EdgeDocumentAIError):
    pass
