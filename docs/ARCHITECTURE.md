# Arquitectura del Proyecto

## Flujo de Datos

El flujo de datos sigue el patrón Repository-Service:
1. **Endpoint/Resolver**: Recibe la petición (REST o GraphQL).
2. **Service**: Contiene la lógica de negocio pura. Orquesta llamadas a repositorios.
3. **Repository**: Maneja el acceso a datos (Queries SQLModel).
4. **DB**: Base de datos PostgreSQL.

## Servicios Compartidos

Usamos servicios compartidos para evitar duplicación de lógica entre REST y GraphQL. Ambos controladores (API Router y Resolvers) llaman a la misma capa de servicio.

## Cómo añadir una nueva entidad

1. **Modelo**: Crear `app/models/entity.py` (SQLModel).
2. **Repositorio**: Crear `app/repositories/entity_repository.py` heredando de `BaseRepository`.
3. **Servicio**: Crear `app/services/entity_service.py` heredando de `BaseService`.
4. **Schema/Type**:
   - Para REST: Crear Pydantic schema en `app/schemas/entity.py`.
   - Para GraphQL: Crear Strawberry Type en `app/graphql/types.py`.
