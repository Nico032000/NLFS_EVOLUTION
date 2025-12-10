"""
Script to add TensorBoard logging to the GeneticAlgorithmRegularized class.

This adds the logger to the __init__, initialize, and evolve methods.
"""

INIT_ADDITION = """
        # TensorBoard logger
        self.logger = None
"""

INITIALIZE_LOGGING = """
        # Initialize TensorBoard logger
        if self.logger is not None:
            self.logger.log_initialization(self.init_fitness, init_size, self.gen_size)
"""

# Modify evolve method to add logging:
EVOLVE_LOGGING_START = """
        # Log hyperparameters at start
        if self.logger is not None and self.index == 0:
            hparams = {
                'gen_size': self.gen_size,
                'total_iterations': max_iter
            }
            self.logger.log_hyperparameters(hparams, {})
"""

EVOLVE_LOGGING_ITERATION = """
            # Log iteration statistics
            if self.logger is not None:
                ages = np.asarray([ind.age for ind in self.gen])
                best_idx = np.argmax(self.fitness)
                self.logger.log_iteration(
                    iteration=k,
                    fitness=self.fitness,
                    child_fitness=f,
                    mutation_success=(f > 0),
                    best_loss_msg=self.gen[best_idx].msg,
                    generation_ages=ages
                )

                # Log population distribution periodically
                self.logger.log_population_distribution(k, self.fitness)
"""

print("To add TensorBoard logging, integrate the above code snippets into:")
print("1. GeneticAlgorithmRegularized.__init__")
print("2. GeneticAlgorithmRegularized.initialize")
print("3. GeneticAlgorithmRegularized.evolve")
print("Or use the complete updated file provided separately.")
