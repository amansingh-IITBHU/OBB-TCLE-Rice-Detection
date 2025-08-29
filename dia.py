from diagrams import Diagram, Cluster, Edge
from diagrams.custom import Custom
from diagrams.generic.device import Mobile
from diagrams.generic.place import Datacenter

def create_detailed_architecture():
    with Diagram("OBB-TCLE: Detailed Architecture", show=False, direction="LR"):
        # Data pipeline
        with Cluster("Data Pipeline"):
            data_acquisition = Mobile("Image Acquisition\n(3024×4032 RGB)")
            preprocessing = Custom("Preprocessing\nResize: 640×640\nNormalization", "🛠️")
            augmentation = Custom("Data Augmentation\nMosaic, Rotation\nBrightness, Noise", "🔄")
            
            data_acquisition >> preprocessing >> augmentation
        
        # Model architecture
        with Cluster("OBB-TCLE Model"):
            with Cluster("Backbone: CSPNeXt-CA", direction="TB"):
                stem = Custom("Stem\n3×Conv, Stride=2\n[3→32→64→64]", "🔻")
                
                with Cluster("Stage 1"):
                    stage1 = Custom("CSPNeXt Blocks ×3\n[64→128]", "🧱")
                    ca1 = Custom("CoordAttention\nReduction=32", "🎯")
                    stage1 >> ca1
                
                with Cluster("Stage 2"):
                    stage2 = Custom("CSPNeXt Blocks ×6\n[128→256]", "🧱")  
                    ca2 = Custom("CoordAttention\nReduction=32", "🎯")
                    stage2 >> ca2
                
                with Cluster("Stage 3"):
                    stage3 = Custom("CSPNeXt Blocks ×9\n[256→512]", "🧱")
                    ca3 = Custom("CoordAttention\nReduction=32", "🎯")
                    stage3 >> ca3
                
                with Cluster("Stage 4"):
                    stage4 = Custom("CSPNeXt Blocks ×3\n[512→1024]", "🧱")
                    # No CA in stage 4
                
                stem >> stage1 >> stage2 >> stage3 >> stage4
            
            with Cluster("Neck: CSPNeXtPAFPN + Transformer", direction="TB"):
                with Cluster("Feature Pyramid"):
                    fpn1 = Custom("Upsample + Concat\n[128→256]", "📊")
                    fpn2 = Custom("Upsample + Concat\n[256→256]", "📊")
                    fpn3 = Custom("Upsample + Concat\n[512→256]", "📊")
                    fpn4 = Custom("Upsample + Concat\n[1024→256]", "📊")
                
                transformer = Custom("Transformer Encoder\nMulti-Head Attention\nMLP, Residual", "🤖")
                
                ca1 >> fpn1
                ca2 >> fpn2  
                ca3 >> fpn3
                stage4 >> fpn4
                
                fpn1 >> transformer
                fpn2 >> transformer
                fpn3 >> transformer
                fpn4 >> transformer
            
            with Cluster("Head: RotatedRTMDetSepBNHead", direction="TB"):
                heads = [
                    Custom("Head 1: 80×80×256\nAnchor: 8×8", "🎯"),
                    Custom("Head 2: 40×40×256\nAnchor: 16×16", "🎯"),
                    Custom("Head 3: 20×20×256\nAnchor: 32×32", "🎯"),
                    Custom("Head 4: 10×10×256\nAnchor: 64×64", "🎯")
                ]
                
                transformer >> heads[0]
                transformer >> heads[1]
                transformer >> heads[2]
                transformer >> heads[3]
        
        # Output and loss
        with Cluster("Output & Loss"):
            bbox_output = Custom("OBB Predictions\n(x, y, w, h, θ)", "📦")
            cls_output = Custom("Class Predictions\n(1 class)", "🏷️")
            conf_output = Custom("Confidence Scores", "⭐")
            
            loss = Custom("Loss Function\nRotated IoU Loss\n+ Focal Loss", "📉")
            
            for head in heads:
                head >> bbox_output
                head >> cls_output
                head >> conf_output
            
            bbox_output >> loss
            cls_output >> loss
            conf_output >> loss
        
        # Training pipeline
        with Cluster("Training Pipeline"):
            optimizer = Custom("Optimizer: AdamW\nlr=0.004, wd=0.05", "⚙️")
            scheduler = Custom("Scheduler: Cosine Annealing\nwith Warmup", "📈")
            training = Datacenter("Training\n100 epochs\nBatch=16", "🏋️")
            
            loss >> optimizer >> scheduler >> training
        
        # Connect data to model
        augmentation >> stem

if __name__ == "__main__":
    create_detailed_architecture()