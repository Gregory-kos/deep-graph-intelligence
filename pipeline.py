import os
import subprocess
import sys
import time
import argparse

class SocialGraphPipeline:
    def __init__(self, output_dir="processed"):
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        
        self.stages = [
            ("Data Preparation", "01_data_preparation.py"),
            ("Network Analysis", "02_network_analysis.py"),
            ("Hyperparameter Tuning", "11_hyperparameter_tuning.py"),
            ("GAT Model Training", "03_gnn_model.py"),
            ("Ensemble Training", "10_ensemble_model.py"),
            ("Advanced Evaluation", "07_advanced_evaluation.py"),
            ("t-SNE Visualization", "08_tsne_visualization.py"),
            ("AI Explainability", "05_gnn_explainer.py"),
            ("Graph Visualization", "04_visualization.py")
        ]

    def log(self, message):
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] 🚀 {message}")

    def run_stage(self, name, script_path):
        self.log(f"Starting Stage: {name}...")
        full_path = os.path.join("msc_social_graph_analysis", script_path)
        
        try:
            result = subprocess.run([sys.executable, full_path], check=True, capture_output=True, text=True)
            self.log(f"Successfully completed: {name}")
            return True
        except subprocess.CalledProcessError as e:
            self.log(f"❌ Error in stage {name}:")
            print(e.stderr)
            return False

    def run_full_pipeline(self):
        self.log("Initializing Full Social Network Analysis Pipeline...")
        start_time = time.time()
        
        for name, script in self.stages:
            success = self.run_stage(name, script)
            if not success:
                self.log(f"Pipeline halted due to error in {name}.")
                return

        end_time = time.time()
        duration = (end_time - start_time) / 60
        self.log(f"✅ Pipeline finished successfully in {duration:.2f} minutes!")
        self.log(f"All artifacts are available in the '{self.output_dir}' directory.")
        self.log("You can now run the dashboard using: streamlit run msc_social_graph_analysis/09_streamlit_app.py")

def main():
    parser = argparse.ArgumentParser(description="Elite Social Network Analysis Pipeline Tool")
    parser.add_argument("--mode", choices=["full", "train", "viz"], default="full", help="Pipeline execution mode")
    args = parser.parse_args()

    pipeline = SocialGraphPipeline()

    if args.mode == "full":
        pipeline.run_full_pipeline()
    elif args.mode == "train":
        # Only run training stages
        pipeline.run_stage("GAT Model Training", "03_gnn_model.py")
        pipeline.run_stage("Ensemble Training", "10_ensemble_model.py")
    elif args.mode == "viz":
        # Only run visualization stages
        pipeline.run_stage("t-SNE Visualization", "08_tsne_visualization.py")
        pipeline.run_stage("Graph Visualization", "04_visualization.py")

if __name__ == "__main__":
    main()
