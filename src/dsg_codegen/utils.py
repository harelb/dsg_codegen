import spark_dsg
import logging
import yaml
logger = logging.getLogger(__name__)


def load_dsg(dsg_filepath, label_path=None):
    """
    Loads a Spark Dynamic Scene Graph (DSG) from the specified file path and optionally augments it with label metadata.
    Args:
        dsg_filepath (str or Path): Path to the DSG file to load.
        label_path (str or Path, optional): Path to a YAML file containing label definitions. If provided, label metadata
            will be added to the DSG's metadata.
    Returns:
        DynamicSceneGraph: The loaded DSG object, potentially augmented with label and layer metadata.
    """
    G =  spark_dsg.DynamicSceneGraph.load(dsg_filepath)
    logging.basicConfig(filename='/tmp/dsg_codegen.log', level=logging.INFO)
    logger.info(f"DSG loaded from {dsg_filepath}")
    
    if label_path:
        logger.info(f"Loading labels from {label_path}")
    
        with open(str(label_path), "r") as fo:
                labelspace = yaml.safe_load(fo)
        id_to_label = {item["label"]: item["name"] for item in labelspace["label_names"]}
        G.metadata.add({"labelspace": id_to_label})
        region_ls = {
            0: "unknown",
            1: "road",
            2: "field",
            3: "shelter",
            4: "indoor",
            5: "stairs",
            6: "sidewalk",
            7: "path",
            8: "boundary",
            9: "shore",
            10: "ground",
            11: "dock",
            12: "parking",
            13: "footing",
        }
        G.metadata.add({"room_labelspace": region_ls})

        layers = {
            2: "Object",
            5: "Building",
            20: "MeshPlace",
            3: "Place",
            4: "Room",
        }

        G.metadata.add({"LayerIdToLayerStr": layers})
        logger.info(f"Labels loaded from {label_path}")
    return G
    
