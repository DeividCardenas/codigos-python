from strawberry.extensions import SchemaExtension

class MyExtension(SchemaExtension):
    def on_operation(self):
        yield
