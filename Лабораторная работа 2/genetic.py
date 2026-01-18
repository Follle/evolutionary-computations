import numpy as np
import random
import matplotlib.pyplot as plt

class GeneticAlgorithm:
    def __init__(self, func, bounds, population_size=100, 
                 generations=100, mutation_rate=0.1, crossover_rate=0.8):
        """
        Инициализация генетического алгоритма
        
        Args:
            func: функция для оптимизации (минимизации)
            bounds: границы поиска для каждой переменной [(min1, max1), (min2, max2), ...]
            population_size: размер популяции
            generations: количество поколений
            mutation_rate: вероятность мутации
            crossover_rate: вероятность кроссовера
        """
        self.func = func
        self.bounds = bounds
        self.num_vars = len(bounds)
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        
        # Для хранения истории
        self.best_fitness_history = []
        self.avg_fitness_history = []
    
    def initialize_population(self):
        """Инициализация случайной популяции"""
        population = []
        for _ in range(self.population_size):
            individual = []
            for bound in self.bounds:
                # Случайное значение в заданных границах
                value = random.uniform(bound[0], bound[1])
                individual.append(value)
            population.append(individual)
        return np.array(population)
    
    def evaluate_fitness(self, population):
        """Вычисление приспособленности (fitness) особей"""
        fitness = []
        for individual in population:
            # Для минимизации функции используем обратное значение или отрицательное
            # Здесь используем exp(-f(x)) для преобразования в fitness (чем меньше f(x), тем больше fitness)
            value = self.func(individual)
            # Преобразуем для минимизации: чем меньше значение функции, тем больше fitness
            fitness.append(1 / (1 + abs(value)))  # Защита от деления на 0
        return np.array(fitness)
    
    def selection(self, population, fitness):
        """Селекция (отбор) особей с использованием метода рулетки"""
        # Нормализуем fitness для вероятностей
        fitness_sum = np.sum(fitness)
        if fitness_sum == 0:
            probabilities = np.ones(len(fitness)) / len(fitness)
        else:
            probabilities = fitness / fitness_sum
        
        # Выбираем индексы особей для скрещивания
        selected_indices = np.random.choice(
            len(population), 
            size=self.population_size, 
            p=probabilities
        )
        return population[selected_indices]
    
    def crossover(self, parent1, parent2):
        """Одноточечный кроссовер"""
        if random.random() < self.crossover_rate:
            # Случайная точка раздела
            crossover_point = random.randint(1, self.num_vars - 1)
            child1 = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])
            child2 = np.concatenate([parent2[:crossover_point], parent1[crossover_point:]])
            return child1, child2
        else:
            return parent1.copy(), parent2.copy()
    
    def mutate(self, individual):
        """Мутация с нормальным распределением"""
        mutated = individual.copy()
        for i in range(self.num_vars):
            if random.random() < self.mutation_rate:
                # Мутация с нормальным распределением вокруг текущего значения
                bound_range = self.bounds[i][1] - self.bounds[i][0]
                mutation = np.random.normal(0, bound_range * 0.1)  # 10% от диапазона
                mutated[i] += mutation
                # Ограничиваем значения границами
                mutated[i] = np.clip(mutated[i], self.bounds[i][0], self.bounds[i][1])
        return mutated
    
    def run(self):
        """Основной цикл генетического алгоритма"""
        # Инициализация популяции
        population = self.initialize_population()
        
        for generation in range(self.generations):
            # Оценка приспособленности
            fitness = self.evaluate_fitness(population)
            
            # Сохранение истории
            best_fitness = np.max(fitness)
            avg_fitness = np.mean(fitness)
            self.best_fitness_history.append(best_fitness)
            self.avg_fitness_history.append(avg_fitness)
            
            # Лучшая особь текущего поколения
            best_index = np.argmax(fitness)
            best_individual = population[best_index]
            best_value = self.func(best_individual)
            
            if generation % 20 == 0 or generation == self.generations - 1:
                print(f"Поколение {generation}: Лучшее значение функции = {best_value:.6f}")
                print(f"Лучшие параметры: {best_individual}")
            
            # Селекция
            selected = self.selection(population, fitness)
            
            # Кроссовер и мутация
            new_population = []
            for i in range(0, self.population_size, 2):
                parent1 = selected[i]
                parent2 = selected[(i + 1) % self.population_size]  # Замыкание в кольцо
                
                # Кроссовер
                child1, child2 = self.crossover(parent1, parent2)
                
                # Мутация
                child1 = self.mutate(child1)
                child2 = self.mutate(child2)
                
                new_population.extend([child1, child2])
            
            # Обновление популяции
            population = np.array(new_population[:self.population_size])
        
        # Финальная оценка
        fitness = self.evaluate_fitness(population)
        best_index = np.argmax(fitness)
        best_individual = population[best_index]
        best_value = self.func(best_individual)
        
        print(f"\nРезультат:")
        print(f"Минимум функции: {best_value:.10f}")
        print(f"Параметры: {best_individual}")
        
        return best_individual, best_value
    
    def plot_history(self):
        """Визуализация истории сходимости"""
        plt.figure(figsize=(10, 6))
        generations = range(len(self.best_fitness_history))
        
        plt.plot(generations, self.best_fitness_history, 'b-', linewidth=2, label='Лучшая приспособленность')
        plt.plot(generations, self.avg_fitness_history, 'r--', linewidth=1.5, label='Средняя приспособленность')
        
        plt.xlabel('Поколение')
        plt.ylabel('Приспособленность (fitness)')
        plt.title('Сходимость генетического алгоритма')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


# Пример использования: поиск минимума функции Растригина
def rastrigin_function(x):
    """
    Функция Растригина - тестовая функция с множеством локальных минимумов
    Глобальный минимум: f(0,0,...,0) = 0
    """
    A = 10
    n = len(x)
    return A * n + sum([(xi**2 - A * np.cos(2 * np.pi * xi)) for xi in x])

def sphere_function(x):
    """
    Сферическая функция (параболоид)
    Глобальный минимум: f(0,0,...,0) = 0
    """
    return sum([xi**2 for xi in x])

def rosenbrock_function(x):
    """
    Функция Розенброка (долина Розенброка)
    Глобальный минимум: f(1,1,...,1) = 0
    """
    return sum([100 * (x[i+1] - x[i]**2)**2 + (1 - x[i])**2 
                for i in range(len(x)-1)])

# Демонстрация работы алгоритма
if __name__ == "__main__":
    print("=" * 60)
    print("ГЕНЕТИЧЕСКИЙ АЛГОРИТМ ДЛЯ ПОИСКА МИНИМУМА ФУНКЦИИ")
    print("=" * 60)
    
    # Выберите тестовую функцию
    test_function = rastrigin_function  # Можно заменить на sphere_function или rosenbrock_function
    dim = 2  # Размерность задачи
    
    # Границы поиска (для функции Растригина обычно [-5.12, 5.12])
    bounds = [(-5.12, 5.12) for _ in range(dim)]
    
    # Создание и запуск генетического алгоритма
    ga = GeneticAlgorithm(
        func=test_function,
        bounds=bounds,
        population_size=100,
        generations=100,
        mutation_rate=0.15,
        crossover_rate=0.85
    )
    
    print(f"\nОптимизация функции: {test_function.__name__}")
    print(f"Размерность: {dim}")
    print(f"Границы поиска: {bounds}")
    print(f"Размер популяции: {ga.population_size}")
    print(f"Количество поколений: {ga.generations}")
    print("-" * 60)
    
    # Запуск алгоритма
    best_solution, best_value = ga.run()
    
    # Визуализация сходимости
    ga.plot_history()
    
    # Визуализация функции (только для 2D)
    if dim == 2:
        # Создание сетки для визуализации
        x = np.linspace(bounds[0][0], bounds[0][1], 100)
        y = np.linspace(bounds[1][0], bounds[1][1], 100)
        X, Y = np.meshgrid(x, y)
        
        # Вычисление значений функции
        Z = np.zeros_like(X)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                Z[i, j] = test_function([X[i, j], Y[i, j]])
        
        # Построение графика
        plt.figure(figsize=(12, 5))
        
        # Контурный график
        plt.subplot(1, 2, 1)
        contour = plt.contour(X, Y, Z, 50, cmap='viridis', alpha=0.8)
        plt.colorbar(contour)
        plt.scatter(best_solution[0], best_solution[1], c='red', s=100, 
                   marker='*', label='Найденный минимум')
        plt.xlabel('x1')
        plt.ylabel('x2')
        plt.title(f'Функция {test_function.__name__}')
        plt.legend()
        
        # 3D поверхность
        plt.subplot(1, 2, 2, projection='3d')
        surf = plt.gca().plot_surface(X, Y, Z, cmap='viridis', 
                                      alpha=0.8, linewidth=0, antialiased=True)
        plt.colorbar(surf)
        plt.scatter(best_solution[0], best_solution[1], best_value, 
                   c='red', s=100, marker='*', label='Найденный минимум')
        plt.xlabel('x1')
        plt.ylabel('x2')
        plt.title(f'3D вид функции {test_function.__name__}')
        plt.legend()
        
        plt.tight_layout()
        plt.show()