import argparse
from dsg_codegen import DSGCodegen

def main():
    parser = argparse.ArgumentParser(description="DSG Codegen Test")
    parser.add_argument('--dsgfile', type=str, required=True, help='Path to the DSG file')
    parser.add_argument('--labelfile', type=str, required=False, help='Path to the labelspace file')
    parser.add_argument('--promptfile', type=str, required=True, help='Path to the prompt YAML file')
    parser.add_argument('--apipromptfile', type=str, required=True, help='API Prompt YAML File')
    parser.add_argument('--anspromptfile', type=str, required=True, help='Answer Prompt YAML File')
    parser.add_argument('--model_provider', type=str, choices=['openai', 'anthropic'], default='openai', help='Model provider to use for code generation')
    parser.add_argument('--model_name', type=str, default='gpt-4.1', help='Model name to use for code generation')
    parser.add_argument('--agentic', type=bool, default=False, help='Use agentic reasoning')
    parser.add_argument('--task' , type=str, required=True, help='The task to solve using the DSG')
    args = parser.parse_args()
    dsg_codgen = DSGCodegen(args)
    dsg_codgen.load_dsg_prompt()
    dsg_codgen.run()
    # You can use dsg_codgen here, for example:
    # print(dsg_codgen)
    
    

if __name__ == '__main__':
    main()
