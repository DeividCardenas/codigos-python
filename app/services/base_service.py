from typing import Generic, TypeVar, Type, List, Optional, Any, Union
from app.repositories.base import BaseRepository, ModelType, CreateSchemaType, UpdateSchemaType
from sqlmodel.ext.asyncio.session import AsyncSession

class BaseService(Generic[ModelType, CreateSchemaType, UpdateSchemaType]):
    def __init__(self, repository: BaseRepository[ModelType, CreateSchemaType, UpdateSchemaType]):
        self.repository = repository

    async def get(self, session: AsyncSession, id: Any) -> Optional[ModelType]:
        return await self.repository.get(session, id)

    async def get_multi(
        self, session: AsyncSession, skip: int = 0, limit: int = 100
    ) -> List[ModelType]:
        return await self.repository.get_multi(session, skip=skip, limit=limit)

    async def create(
        self, session: AsyncSession, obj_in: CreateSchemaType
    ) -> ModelType:
        return await self.repository.create(session, obj_in=obj_in)

    async def update(
        self,
        session: AsyncSession,
        db_obj: ModelType,
        obj_in: Union[UpdateSchemaType, dict[str, Any]]
    ) -> ModelType:
        return await self.repository.update(session, db_obj=db_obj, obj_in=obj_in)

    async def remove(
        self, session: AsyncSession, id: Any
    ) -> Optional[ModelType]:
        return await self.repository.remove(session, id=id)
