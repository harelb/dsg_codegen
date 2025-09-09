import spark_dsg
import inspect
import re

def get_pybind_signature(func):
    """
    Parses a pybind11 function's docstring to extract its signature.
    """
    if not func or not hasattr(func, '__doc__') or not func.__doc__:
        return None

    # The signature is usually the first line of the docstring.
    first_line = func.__doc__.split('\n')[0]

    # Regex to capture: function_name(arguments) -> return_type
    match = re.match(r"(\w+)\((.*)\)\s*->\s*(.*)", first_line)
    if not match:
        return {"name": func.__name__, "error": "Signature not found in docstring."}

    name, args_str, return_type = match.groups()

    params = []
    if args_str:
        # Split arguments by comma, but be careful not to split inside templates <>
        args = re.split(r',\s*(?![^<]*>)', args_str)
        for arg in args:
            if not arg: continue
            
            # Split "name: type"
            parts = arg.split(':')
            param_name = parts[0].strip()
            param_type = parts[1].strip() if len(parts) > 1 else 'Any'
            
            # Clean up default values like '= <BoundingBoxType.AABB: 1>'
            param_type = param_type.split('=')[0].strip()
            
            params.append({"name": param_name, "type": param_type})

    return {
        "name": name,
        "parameters": params,
        "returns": return_type.strip()
    }

# --- 1. Analyze a Top-Level Pybind Function ---
print("## Analyzing a Top-Level Function")
func_to_inspect = spark_dsg.compute_ancestor_bounding_box
signature = get_pybind_signature(func_to_inspect)

if signature:
    print(f"Function: {signature.get('name')}")
    print(f"  Returns: {signature.get('returns')}")
    print("  Parameters:")
    for param in signature.get('parameters', []):
        print(f"    - {param['name']}: {param['type']}")
else:
    print(f"Could not parse signature for {func_to_inspect.__name__}")

print("-" * 20)


# --- 2. Analyze Methods of a Pybind Class ---
print("\n## Analyzing Methods of DynamicSceneGraph")
Class_to_inspect = spark_dsg.DynamicSceneGraph

for name, method in inspect.getmembers(Class_to_inspect):
    # Skip internal/dunder methods
    if name.startswith('_'):
        continue

    # Ensure it's a callable method bound to the class
    if callable(method):
        method_sig = get_pybind_signature(method)
        if method_sig and "error" not in method_sig:
            print(f"\nMethod: {method_sig.get('name')}")
            print(f"  Returns: {method_sig.get('returns')}")
            print("  Parameters:")
            for param in method_sig.get('parameters', []):
                # The first parameter is usually 'self', we can skip it
                if param['name'] == 'self':
                    continue
                print(f"    - {param['name']}: {param['type']}")