from . import utils
from openai import OpenAI
import ollama
import anthropic
import yaml
from typing import Dict, Any, List
import os
import re
import spark_dsg

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DSGCodegen:
    def __init__(self, args):
        self.args = args
        self.scene_graph = utils.load_dsg(args.dsgfile, args.labelfile)
        self._setup_model_client()
        
        
    def run(self, max_attempts: int = 3):
        attempt = 0
        code = self.generate_code()
        while attempt < max_attempts:
            success, result = self.execute_generated_code(code)
            if success and result is not None:
                break
            attempt += 1
            if attempt < max_attempts:
                code = self.reprompt(result)
        final_answer = self.get_final_result(code, result)
        print("Final Answer:", final_answer)
        return final_answer

    def load_dsg_prompt(self, include_descriptions: bool = False, include_examples: bool = False) -> str:
        """
        Loads the API specification from a YAML file and formats it into a string prompt.

        Args:
            include_descriptions: If True, include descriptions for classes, methods, etc.
            include_examples: If True, include code examples.

        Returns:
            A formatted string representing the public API surface.
        """
        with open(self.args.apipromptfile, "r") as f:
            prompt_yaml = yaml.safe_load(f)

        api_spec = prompt_yaml.get("api", {})
        prompt_parts = []

        # --- API Header ---
        api_name = api_spec.get("name", "API")
        api_version = api_spec.get("version", "")
        prompt_parts.append(f"# {api_name} API Reference (Version {api_version})\n")
        if include_descriptions and api_spec.get("description"):
            prompt_parts.append(f"{api_spec['description']}\n")

        # --- Process Classes ---
        for cls in api_spec.get("classes", []):
            class_name = cls.get("name")
            if not class_name:
                continue
            include_class = cls.get("include", False)
            if not include_class:
                continue
          
            prompt_parts.append(f"## class {class_name}:")
            if include_descriptions and cls.get("description"):
                prompt_parts.append(f'  """{cls["description"]}"""')

            # Constructor
            constructor_data = cls.get("constructor")
            if constructor_data and constructor_data.get("include") is True:
                prompt_parts.append(
                    self._format_callable(
                        constructor_data, class_name, is_constructor=True,
                        include_descriptions=include_descriptions,
                        include_examples=include_examples
                    )
                )

            # Properties
            properties = cls.get("properties", [])
            if properties:
                prop_lines = ["\n  # Properties"]
                for prop in properties:
                    prop_line = f"  {prop['name']}: {prop['type']}"
                    if include_descriptions and prop.get("description"):
                        prop_line += f"  # {prop['description']}"
                    prop_lines.append(prop_line)
                prompt_parts.append("\n".join(prop_lines))

            # Methods
            methods = [m for m in cls.get("methods", []) if m.get("include") is True]
            if methods:
                prompt_parts.append("\n  # Methods")
                for method in methods:
                    prompt_parts.append(
                        self._format_callable(
                            method, class_name, is_constructor=False,
                            include_descriptions=include_descriptions,
                            include_examples=include_examples
                        )
                    )
            
            # Nested Enums
            enums = cls.get("enums", [])
            if enums:
                prompt_parts.append("\n  # Enums")
                for enum in enums:
                    prompt_parts.append(f"  class {enum['name']}:")
                    for val in enum.get('values', []):
                         prompt_parts.append(f"    {val} = ...")

            prompt_parts.append("\n" + "-"*40 + "\n") # Separator

        # --- Process Top-Level Enums ---
        enums = api_spec.get("enums", [])
        if enums:
            for enum in enums:
                prompt_parts.append(f"class {enum['name']}:")
                if include_descriptions and enum.get("description"):
                    prompt_parts.append(f'  """{enum["description"]}"""')
                for val in enum.get('values', []):
                    name = val if isinstance(val, str) else val.get('name')
                    desc = ""
                    if include_descriptions and isinstance(val, dict) and val.get('description'):
                        desc = f"  # {val['description']}"
                    prompt_parts.append(f"  {name} = ...{desc}")
                prompt_parts.append("")

        return "\n".join(prompt_parts)
    
    
    
            
    def _format_callable(
        self,
        data: Dict[str, Any],
        class_name: str,
        is_constructor: bool,
        include_descriptions: bool,
        include_examples: bool,
    ) -> str:
        """Helper to format a method or constructor into a string."""
        parts = []
        
        # --- Signature ---
        name = "__init__" if is_constructor else data.get("name", "")
        
        # Format inputs/parameters
        inputs = data.get("inputs", [])
        params = ["self"] if not data.get("is_static", False) else []
        for param in inputs:
            params.append(f"{param['name']}: {param['type']}")
        param_str = ", ".join(params)
        
        # Format output/return type
        output_str = ""
        if not is_constructor and "output" in data and data["output"]["type"] != "None":
            output_str = f" -> {data['output']['type']}"
            
        signature = f"  def {name}({param_str}){output_str}:"
        parts.append(signature)

        # --- Docstring ---
        if include_descriptions:
            description = data.get("description", "")
            docstring_parts = [f'    """{description}']
            
            if inputs:
                docstring_parts.append("\n    Args:")
                for param in inputs:
                    param_desc = param.get('description', '')
                    docstring_parts.append(f"      {param['name']} ({param['type']}): {param_desc}")

            if output_str:
                output_data = data.get("output", {})
                output_desc = output_data.get('description', '')
                docstring_parts.append("\n    Returns:")
                docstring_parts.append(f"      {output_data['type']}: {output_desc}")

            docstring_parts.append('    """')
            parts.append("\n".join(docstring_parts))

        # --- Example ---
        if include_examples and data.get("example"):
            example = data["example"].strip()
            # Indent the example block for clarity
            indented_example = "\n".join([f"    # {line}" for line in example.split('\n')])
            parts.append(f"    # Example:\n{indented_example}")

        return "\n".join(parts)
        
        
    def _setup_model_client(self):
        if self.args.model_provider == "openai":
            key = os.getenv("OPENAI_API_KEY")
            if not key:
                raise ValueError("OPENAI_API_KEY environment variable not set.")
            self.openai_client = OpenAI(api_key=key)
        else:
            raise ValueError(f"Unsupported model provider: {self.args.model_provider}")
        

    def generate_code(self):
        if self.args.model_provider == "openai":
            code = self.generate_code_openai()
            return code
        else:
            raise ValueError(f"Unsupported model provider: {self.args.model_provider}") 
    
    
    def format_prompt_openai(self):
        """
        Loads the system prompt from the YAML file and the API prompt from load_dsg_prompt,
        and returns a list of OpenAI message dicts: system and user.
        """
        # Load system prompt from YAML (promptfile)
        with open(self.args.promptfile, "r") as f:
            prompt_yaml = yaml.safe_load(f)
        system_prompt = prompt_yaml.get("system")
        user_prompt = prompt_yaml.get("user_examples")  
        print("System Prompt:", system_prompt)  # Debugging
        print("User Prompt:", user_prompt)      # Debugging
        
        print("YAML raw content:\n", open(self.args.promptfile).read())
        print("YAML parsed:", prompt_yaml.keys())


        # Load API prompt for user message
        api_prompt = self.load_dsg_prompt()
        
        print("API Prompt:", api_prompt)  # Debugging

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": api_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "user", "content": self.args.task + " Return only the python code (def solve_task(G)) between <python>...</python> tags. "}
        ]
        print("Formatted OpenAI Messages:", messages)  # For debugging
        input_text = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in messages if m["content"]])
        return input_text
        
    
    def generate_code_openai(self):
        openai_input = self.format_prompt_openai()
        logger.info(f"OpenAI Input Messages: {openai_input}")
        response = self.openai_client.responses.create(
            model=self.args.model_name,
            input=openai_input,
        )
        logger.info(f"OpenAI Response: {response}")
        print("Generated Code Response:", response.output_text)
        return response.output_text


    def execute_generated_code(self, code: str):
            # Extract code between <python>...</python> tags if present
            python_code_match = re.search(r"<python>(.*?)</python>", code, re.DOTALL)
            if not python_code_match:
                logger.warning("No <python>...</python> tags found in the generated code.")
                return
            code_to_execute = python_code_match.group(1).strip()
                
            try:
                # Create a local scope to execute the code in
                local_scope = {}
                
                exec_globals = {'spark_dsg': spark_dsg} # Assuming you have `import spark_dsg as dsg` at the top
                
                # Execute the code, which defines the 'solve_task' function in the local_scope
                exec(code_to_execute, exec_globals, local_scope)

                # Now, get the function from the scope and call it
                solve_task_func = local_scope.get('solve_task')
                if callable(solve_task_func):
                    logger.info("Executing function 'solve_task'...")
                    # Call the function with the scene graph
                    result = solve_task_func(self.scene_graph)
                    logger.info(f"Execution successful. Result: {result}")
                    return True, result
                else:
                    logger.error("'solve_task' function not found in the generated code.")
                    return False, "'solve_task' function not found in the generated code."

            except Exception as e:
                logger.error(f"Error executing generated code: {e}", exc_info=True)
                return False, str(e)
            
    def reprompt(self, error_message: str):
        logger.info(f"Re-prompting due to error: {error_message}")
        openai_prompt = self.format_prompt_openai()
        if error_message is None:
            error_message = "The code returned None. Was the code accurate? Please re-evaluate."
        reprompt_input = openai_prompt + f"\nThe previous code resulted in the following error: {error_message}\nPlease correct the code and return the full function in <python>...</python> tags."
        response = self.openai_client.responses.create(
            model=self.args.model_name,
            input=reprompt_input,
        )
        logger.info(f"Re-prompt Response: {response}")
        return response.output_text
        
            
            
    def get_final_result(self, generated_code, code_result):
        with open(self.args.anspromptfile, "r") as f:
            prompt_yaml = yaml.safe_load(f)
        system_prompt = prompt_yaml.get("system")
        user_prompt_template = prompt_yaml.get("user", "")
        user_prompt = user_prompt_template.replace("{{ task }}", self.args.task)\
                         .replace("{{ python_code }}", generated_code if generated_code else "No code generated")\
                         .replace("{{ code_output }}", str(code_result) if code_result else "No output")
        
        # Query openai for the final answer
        response = self.openai_client.responses.create(
            model=self.args.model_name,
            input=f"SYSTEM: {system_prompt}\nUSER: {user_prompt}\n",
        )
        logger.info(f"Final Answer Response: {response}")
        print("Final Answer Response:", response.output_text)
        return response.output_text
    
        
            
            
            
