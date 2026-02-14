import strawberry
from app.graphql.types import HelloType

@strawberry.type
class Query:
    @strawberry.field
    def hello(self) -> HelloType:
        return HelloType(message="Hello World from GraphQL")
