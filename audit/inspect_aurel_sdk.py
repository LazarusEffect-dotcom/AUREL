import aurel
import inspect

print("=" * 65)
print("AUREL PYTHON SDK — INFERENCE API INSPECTION")
print("=" * 65)

print("\nEXPORTED SDK SYMBOLS:")
for name in dir(aurel):
    if not name.startswith("_"):
        obj = getattr(aurel, name)
        if inspect.isclass(obj) or inspect.isfunction(obj):
            print(f"\n{name}: {obj}")

            try:
                print("Signature:", inspect.signature(obj))
            except Exception:
                pass

            if inspect.isclass(obj):
                for method_name in dir(obj):
                    if method_name.startswith("_"):
                        continue

                    method = getattr(obj, method_name)

                    if callable(method):
                        try:
                            signature = inspect.signature(method)
                        except Exception:
                            signature = "(signature unavailable)"

                        print(f"  {method_name}{signature}")

print("\n" + "=" * 65)
