from model_fine_tuning import ModelManager

if __name__ == "__main__":
    data_training_size = (3000, 3000, 3000, 1000, 5000)
    batches_sizes = (32, 16, 64, 32, 32)
    learning_rate = (1e-5, 1e-4, 1e-4, 1e-4, 1e-4)
    epochs = (10, 10, 10, 10, 10)
    fine_tuned_deep = ("layer4", "layer4", "layer4", "layer4", "layer4")
    experiment = {
        i + 6: [data_training_size[i], batches_sizes[i], learning_rate[i], fine_tuned_deep[i], epochs[i]]
        for i in range(0, len(data_training_size))
    }
    print(experiment)
    for key, element in experiment.items():
        model_manager = ModelManager(data_size=element[0], stage=element[3],
                                     batch_size=element[1], save_name=f"model_experiment{key}")
        model_manager.train(epochs=element[4], lr=element[2], stage=element[3])
        model_manager.test_results()
        model_manager.save_history()
