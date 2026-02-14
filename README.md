# Factus Challenge API (Hybrid REST/GraphQL)

## Descripción
Sistema de facturación de alto rendimiento.

## Stack Tecnológico
* Python 3.11
* FastAPI
* Strawberry GraphQL
* SQLModel (Async)
* PostgreSQL

## Características Clave
* Arquitectura de Servicios
* Optimización N+1
* Error Handling centralizado

## Quick Start
1. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```
2. Levantar el servidor:
   ```bash
   uvicorn app.main:app --reload
   ```

## Enlaces a documentación
* Swagger: [/docs](http://localhost:8000/docs)
* GraphQL Playground: [/graphql](http://localhost:8000/graphql)
