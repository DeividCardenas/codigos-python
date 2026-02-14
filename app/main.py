from fastapi import FastAPI
from strawberry.fastapi import GraphQLRouter
from app.core.config import settings
from app.api.v1.router import api_router
from app.graphql.schema import schema

app = FastAPI(
    title=settings.PROJECT_NAME,
    openapi_url=f"{settings.API_V1_STR}/openapi.json"
)

graphql_app = GraphQLRouter(schema)

app.include_router(api_router, prefix=settings.API_V1_STR)
app.include_router(graphql_app, prefix="/graphql")

@app.get("/")
def root():
    return {"message": "Welcome to Factus Challenge API"}
