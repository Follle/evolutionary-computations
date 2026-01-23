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
    
    def run(self, verbose=True):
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
            
            if verbose and (generation % 20 == 0 or generation == self.generations - 1):
                print(f"  Поколение {generation}: Лучшее значение функции = {best_value:.6f}")
            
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
        
        if verbose:
            print(f"  Результат:")
            print(f"  Минимум функции: {best_value:.10f}")
            print(f"  Параметры: {best_individual}")
        
        return best_individual, best_value
    
    def plot_history(self, title="Сходимость генетического алгоритма"):
        """Визуализация истории сходимости"""
        plt.figure(figsize=(10, 6))
        generations = range(len(self.best_fitness_history))
        
        plt.plot(generations, self.best_fitness_history, 'b-', linewidth=2, label='Лучшая приспособленность')
        plt.plot(generations, self.avg_fitness_history, 'r--', linewidth=1.5, label='Средняя приспособленность')
        
        plt.xlabel('Поколение')
        plt.ylabel('Приспособленность (fitness)')
        plt.title(title)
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


def plot_function_2d(func, best_solution, best_value, bounds, func_name):
    """Визуализация 2D функции с найденным минимумом"""
    # Создание сетки для визуализации
    x = np.linspace(bounds[0][0], bounds[0][1], 100)
    y = np.linspace(bounds[1][0], bounds[1][1], 100)
    X, Y = np.meshgrid(x, y)
    
    # Вычисление значений функции
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i, j] = func([X[i, j], Y[i, j]])
    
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
    plt.title(f'Функция {func_name} (контурный график)')
    plt.legend()
    
    # 3D поверхность
    ax = plt.subplot(1, 2, 2, projection='3d')
    surf = ax.plot_surface(X, Y, Z, cmap='viridis', 
                          alpha=0.8, linewidth=0, antialiased=True)
    plt.colorbar(surf)
    
    ax.scatter([best_solution[0]], [best_solution[1]], [best_value], 
               c='red', s=100, marker='*', label='Найденный минимум')
    ax.set_xlabel('x1')
    ax.set_ylabel('x2')
    ax.set_zlabel('f(x)')
    plt.title(f'3D вид функции {func_name}')
    plt.legend()
    
    plt.tight_layout()
    plt.show()


# Демонстрация работы алгоритма для всех функций
if __name__ == "__main__":
    print("=" * 70)
    print("ГЕНЕТИЧЕСКИЙ АЛГОРИТМ ДЛЯ ПОИСКА МИНИМУМА ФУНКЦИЙ")
    print("=" * 70)
    
    # Параметры алгоритма
    dim = 2  # Размерность задачи
    population_size = 100
    generations = 100
    mutation_rate = 0.15
    crossover_rate = 0.85
    
    # Список функций для тестирования
    test_functions = [
        ("Функция Растригина", rastrigin_function, [(-5.12, 5.12) for _ in range(dim)]),
        ("Сферическая функция", sphere_function, [(-5.0, 5.0) for _ in range(dim)]),
        ("Функция Розенброка", rosenbrock_function, [(-2.0, 2.0) for _ in range(dim)])
    ]
    
    results = []
    
    # Тестирование всех функций
    for func_name, func, bounds in test_functions:
        print("\n" + "=" * 60)
        print(f"ОПТИМИЗАЦИЯ: {func_name}")
        print("=" * 60)
        
        print(f"Характеристики функции:")
        print(f"  - Размерность: {dim}")
        print(f"  - Границы поиска: {bounds}")
        print(f"  - Глобальный минимум: {func([0]*dim) if 'Растригин' in func_name or 'Сферическая' in func_name else func([1]*dim)}")
        
        # Создание и запуск генетического алгоритма
        ga = GeneticAlgorithm(
            func=func,
            bounds=bounds,
            population_size=population_size,
            generations=generations,
            mutation_rate=mutation_rate,
            crossover_rate=crossover_rate
        )
        
        print(f"\nПараметры алгоритма:")
        print(f"  - Размер популяции: {population_size}")
        print(f"  - Количество поколений: {generations}")
        print(f"  - Вероятность мутации: {mutation_rate}")
        print(f"  - Вероятность кроссовера: {crossover_rate}")
        print("-" * 60)
        
        # Запуск алгоритма
        best_solution, best_value = ga.run()
        
        # Сохранение результатов
        results.append({
            'name': func_name,
            'solution': best_solution,
            'value': best_value,
            'algorithm': ga
        })
        
        # Визуализация сходимости для этой функции
        ga.plot_history(f"Сходимость для {func_name}")
    
    # Сводная таблица результатов
    print("\n" + "=" * 70)
    print("СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
    print("=" * 70)
    
    print(f"{'Функция':<25} {'Найденный минимум':<20} {'Параметры':<30}")
    print("-" * 80)
    
    for result in results:
        func_name = result['name']
        best_value = result['value']
        best_solution = result['solution']
        
        print(f"{func_name:<25} {best_value:<20.10f} {str(np.round(best_solution, 6)):<30}")
    
    # Визуализация всех функций (только для 2D)
    if dim == 2:
        for result in results:
            func_name = result['name']
            func = None
            
            # Определяем, какая функция использовалась
            if "Растригина" in func_name:
                func = rastrigin_function
                bounds = [(-5.12, 5.12) for _ in range(dim)]
            elif "Сферическая" in func_name:
                func = sphere_function
                bounds = [(-5.0, 5.0) for _ in range(dim)]
            elif "Розенброка" in func_name:
                func = rosenbrock_function
                bounds = [(-2.0, 2.0) for _ in range(dim)]
            
            plot_function_2d(func, result['solution'], result['value'], bounds, func_name)
    
    # Сравнительный график сходимости всех функций
    plt.figure(figsize=(12, 8))
    
    for i, result in enumerate(results):
        plt.subplot(2, 2, i+1)
        generations = range(len(result['algorithm'].best_fitness_history))
        
        plt.plot(generations, result['algorithm'].best_fitness_history, 'b-', linewidth=2, label='Лучшая приспособленность')
        plt.plot(generations, result['algorithm'].avg_fitness_history, 'r--', linewidth=1.5, label='Средняя приспособленность')
        
        plt.xlabel('Поколение')
        plt.ylabel('Приспособленность (fitness)')
        plt.title(f'Сходимость для {result["name"]}')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    # Общий график лучших значений fitness
    plt.subplot(2, 2, 4)
    for result in results:
        generations = range(len(result['algorithm'].best_fitness_history))
        plt.plot(generations, result['algorithm'].best_fitness_history, linewidth=2, label=result['name'])
    
    plt.xlabel('Поколение')
    plt.ylabel('Лучшая приспособленность')
    plt.title('Сравнение сходимости всех функций')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()