# API Guide

## REST API Examples

### Login
```bash
curl -X POST "http://localhost:8000/api/v1/login" -H "Content-Type: application/json" -d '{"username": "admin", "password": "password"}'
```

### Crear Factura
```bash
curl -X POST "http://localhost:8000/api/v1/invoices" -H "Authorization: Bearer TOKEN" -d '{"amount": 100, "client_id": 1}'
```

## GraphQL API Examples

### Dashboard Query
```graphql
query {
  dashboard {
    totalSales
    pendingInvoices
  }
}
```

### Crear Lote Mutation
```graphql
mutation {
  createBatch(input: {
    name: "Lote 2024-01"
  }) {
    id
    status
  }
}
```
