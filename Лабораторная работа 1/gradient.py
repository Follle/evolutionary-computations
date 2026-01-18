import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from typing import Callable, List, Tuple, Dict
import time
from dataclasses import dataclass
from scipy.optimize import minimize
import seaborn as sns

@dataclass
class OptimizationResult:
    """Результат оптимизации"""
    function_name: str
    start_point: np.ndarray
    found_minimum: np.ndarray
    true_minimum: np.ndarray
    function_value: float
    true_value: float
    iterations: int
    time_elapsed: float
    convergence: bool
    error: float
    learning_rate: float
    path_length: float

class EnhancedGradientDescent:
    """Улучшенный градиентный спуск с анализом и статистикой"""
    
    def __init__(self, 
                 learning_rate: float = 0.01,
                 max_iter: int = 5000,
                 tolerance: float = 1e-8,
                 use_momentum: bool = False,
                 momentum: float = 0.9):
        """
        Инициализация оптимизатора
        
        Args:
            learning_rate: Скорость обучения
            max_iter: Максимальное число итераций
            tolerance: Критерий остановки
            use_momentum: Использовать момент для ускорения
            momentum: Коэффициент момента
        """
        self.lr = learning_rate
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.use_momentum = use_momentum
        self.momentum = momentum
        self.history = []
        self.path = []
        
    def compute_gradient(self, f: Callable, x: np.ndarray, eps: float = 1e-7) -> np.ndarray:
        """Вычисление градиента численным методом"""
        grad = np.zeros_like(x)
        for i in range(len(x)):
            x_plus = x.copy()
            x_minus = x.copy()
            x_plus[i] += eps
            x_minus[i] -= eps
            grad[i] = (f(x_plus) - f(x_minus)) / (2 * eps)
        return grad
    
    def optimize(self, 
                 f: Callable, 
                 x0: np.ndarray, 
                 true_minimum: np.ndarray = None) -> Tuple[np.ndarray, List]:
        """
        Оптимизация функции
        
        Args:
            f: Оптимизируемая функция
            x0: Начальная точка
            true_minimum: Истинный минимум (для анализа)
            
        Returns:
            Найденный минимум и история значений
        """
        start_time = time.time()
        x = x0.copy()
        velocity = np.zeros_like(x)
        self.history = [f(x)]
        self.path = [x.copy()]
        
        for i in range(self.max_iter):
            # Вычисление градиента
            grad = self.compute_gradient(f, x)
            
            # Обновление с моментом
            if self.use_momentum:
                velocity = self.momentum * velocity - self.lr * grad
                x_new = x + velocity
            else:
                x_new = x - self.lr * grad
            
            # Сохранение истории
            self.history.append(f(x_new))
            self.path.append(x_new.copy())
            
            # Критерий остановки
            if np.linalg.norm(x_new - x) < self.tolerance:
                print(f"✓ Сходимость достигнута на итерации {i+1}")
                break
                
            x = x_new
            
            if i == self.max_iter - 1:
                print("⚠ Достигнут предел итераций")
                
        self.time_elapsed = time.time() - start_time
        self.iterations = i + 1
        
        return x, self.history
    
    def analyze_result(self, 
                      f: Callable,
                      x_opt: np.ndarray,
                      x0: np.ndarray,
                      true_minimum: np.ndarray,
                      function_name: str) -> OptimizationResult:
        """Анализ результатов оптимизации"""
        
        # Вычисление длины пути
        path_length = 0
        for i in range(1, len(self.path)):
            path_length += np.linalg.norm(self.path[i] - self.path[i-1])
        
        # Ошибка
        if true_minimum is not None:
            error = np.linalg.norm(x_opt - true_minimum)
            true_value = f(true_minimum)
        else:
            error = np.nan
            true_value = np.nan
            
        return OptimizationResult(
            function_name=function_name,
            start_point=x0,
            found_minimum=x_opt,
            true_minimum=true_minimum,
            function_value=f(x_opt),
            true_value=true_value,
            iterations=self.iterations,
            time_elapsed=self.time_elapsed,
            convergence=len(self.history) < self.max_iter,
            error=error,
            learning_rate=self.lr,
            path_length=path_length
        )
    
    def plot_convergence(self, title: str = "Сходимость градиентного спуска"):
        """Визуализация сходимости"""
        plt.figure(figsize=(12, 4))
        
        plt.subplot(131)
        plt.plot(self.history, 'b-', linewidth=2, alpha=0.7)
        plt.xlabel('Итерация')
        plt.ylabel('Значение функции')
        plt.title('Значение функции')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(132)
        plt.semilogy(self.history, 'r-', linewidth=2, alpha=0.7)
        plt.xlabel('Итерация')
        plt.ylabel('log(Значение функции)')
        plt.title('Логарифмическая шкала')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(133)
        grad_norms = [np.abs(self.history[i] - self.history[i-1]) 
                     for i in range(1, len(self.history))]
        plt.plot(grad_norms, 'g-', linewidth=2, alpha=0.7)
        plt.xlabel('Итерация')
        plt.ylabel('Изменение функции')
        plt.title('Скорость сходимости')
        plt.grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        plt.show()
    
    def plot_optimization_path_2d(self, f: Callable, x_range=(-10, 10), y_range=(-10, 10)):
        """Визуализация пути оптимизации для 2D функций"""
        if len(self.path[0]) != 2:
            print("Визуализация пути доступна только для 2D функций")
            return
            
        # Создание сетки
        x = np.linspace(x_range[0], x_range[1], 100)
        y = np.linspace(y_range[0], y_range[1], 100)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)
        
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                Z[i, j] = f(np.array([X[i, j], Y[i, j]]))
        
        # Визуализация
        plt.figure(figsize=(10, 8))
        
        # Контурный график
        contour = plt.contour(X, Y, Z, levels=30, cmap='viridis', alpha=0.7)
        plt.colorbar(contour, label='f(x,y)')
        
        # Путь оптимизации
        path_array = np.array(self.path)
        plt.plot(path_array[:, 0], path_array[:, 1], 'r-', linewidth=2, 
                marker='o', markersize=4, label='Путь спуска')
        plt.scatter(path_array[0, 0], path_array[0, 1], color='blue', 
                   s=200, marker='s', label='Начало')
        plt.scatter(path_array[-1, 0], path_array[-1, 1], color='red', 
                   s=200, marker='*', label='Конец')
        
        plt.xlabel('x')
        plt.ylabel('y')
        plt.title('Путь градиентного спуска')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()

# ============================================================================
# ТЕСТОВЫЕ ФУНКЦИИ
# ============================================================================

class TestFunctions:
    """Библиотека тестовых функций для оптимизации"""
    
    @staticmethod
    def quadratic(x: np.ndarray) -> float:
        """Простая квадратичная функция"""
        return np.sum((x - np.array([2, 3]))**2)
    
    @staticmethod
    def quadratic_true_min():
        return np.array([2, 3])
    
    @staticmethod
    def rosenbrock(x: np.ndarray) -> float:
        """Функция Розенброка"""
        a = 1
        b = 100
        return (a - x[0])**2 + b * (x[1] - x[0]**2)**2
    
    @staticmethod
    def rosenbrock_true_min():
        return np.array([1, 1])
    
    @staticmethod
    def rastrigin(x: np.ndarray) -> float:
        """Функция Растригина (много локальных минимумов)"""
        A = 10
        n = len(x)
        return A * n + np.sum(x**2 - A * np.cos(2 * np.pi * x))
    
    @staticmethod
    def rastrigin_true_min():
        return np.array([0, 0])
    
    @staticmethod
    def himmelblau(x: np.ndarray) -> float:
        """Функция Химмельблау (4 минимума)"""
        return (x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2
    
    @staticmethod
    def himmelblau_true_mins():
        return [
            np.array([3.0, 2.0]),
            np.array([-2.805118, 3.131312]),
            np.array([-3.779310, -3.283186]),
            np.array([3.584428, -1.848126])
        ]
    
    @staticmethod
    def sphere(x: np.ndarray) -> float:
        """Сферическая функция"""
        return np.sum(x**2)
    
    @staticmethod
    def sphere_true_min():
        return np.array([0, 0])
    
    @staticmethod
    def beale(x: np.ndarray) -> float:
        """Функция Била"""
        return (1.5 - x[0] + x[0]*x[1])**2 + \
               (2.25 - x[0] + x[0]*x[1]**2)**2 + \
               (2.625 - x[0] + x[0]*x[1]**3)**2
    
    @staticmethod
    def beale_true_min():
        return np.array([3, 0.5])

# ============================================================================
# ЭКСПЕРИМЕНТЫ И АНАЛИЗ
# ============================================================================

class OptimizationExperiment:
    """Проведение экспериментов с градиентным спуском"""
    
    def __init__(self):
        self.results = []
        
    def run_experiment(self, 
                      function: Callable,
                      true_min_func: Callable,
                      function_name: str,
                      start_points: List[np.ndarray],
                      learning_rates: List[float]):
        """Запуск эксперимента для функции"""
        
        print(f"\n{'='*60}")
        print(f"ФУНКЦИЯ: {function_name}")
        print(f"{'='*60}")
        
        for i, x0 in enumerate(start_points):
            print(f"\nНачальная точка {i+1}: {x0}")
            
            for lr in learning_rates:
                optimizer = EnhancedGradientDescent(
                    learning_rate=lr,
                    max_iter=2000,
                    tolerance=1e-8,
                    use_momentum=True
                )
                
                # Запуск оптимизации
                x_opt, history = optimizer.optimize(function, x0)
                
                # Анализ результатов
                true_min = true_min_func()
                if isinstance(true_min, list):
                    # Для функций с несколькими минимумами
                    errors = [np.linalg.norm(x_opt - tm) for tm in true_min]
                    closest_idx = np.argmin(errors)
                    true_min = true_min[closest_idx]
                
                result = optimizer.analyze_result(
                    function, x_opt, x0, true_min, function_name
                )
                
                self.results.append(result)
                
                print(f"  LR={lr:.4f}: x_opt={x_opt.round(4)}, "
                      f"f={result.function_value:.6f}, "
                      f"итераций={result.iterations}, "
                      f"ошибка={result.error:.6f}")
    
    def generate_report(self):
        """Генерация отчета по всем экспериментам"""
        
        # Преобразование в DataFrame
        data = []
        for r in self.results:
            data.append({
                'Функция': r.function_name,
                'Начальная точка': str(r.start_point.round(2)),
                'Найденный минимум': str(r.found_minimum.round(4)),
                'Истинный минимум': str(r.true_minimum.round(4)),
                'Значение функции': r.function_value,
                'Истинное значение': r.true_value,
                'Итерации': r.iterations,
                'Время (с)': r.time_elapsed,
                'Сходимость': r.convergence,
                'Ошибка': r.error,
                'Скорость обучения': r.learning_rate,
                'Длина пути': r.path_length
            })
        
        df = pd.DataFrame(data)
        
        # Вывод сводной статистики
        print("\n" + "="*80)
        print("СВОДНАЯ СТАТИСТИКА")
        print("="*80)
        
        stats = df.groupby('Функция').agg({
            'Итерации': ['mean', 'std', 'min', 'max'],
            'Время (с)': ['mean', 'std'],
            'Ошибка': ['mean', 'std', 'min'],
            'Сходимость': 'sum'
        }).round(3)
        
        print(stats)
        
        # Успешность сходимости
        print("\n" + "="*80)
        print("УСПЕШНОСТЬ СХОДИМОСТИ")
        print("="*80)
        
        success_rate = df.groupby('Функция')['Сходимость'].mean() * 100
        for func, rate in success_rate.items():
            print(f"{func}: {rate:.1f}% успешных сходимостей")
        
        # Визуализация
        self.plot_results(df)
        
        return df
    
    def plot_results(self, df):
        """Визуализация результатов"""
        plt.figure(figsize=(15, 10))
        
        # График 1: Итерации по функциям
        plt.subplot(231)
        sns.boxplot(x='Функция', y='Итерации', data=df)
        plt.title('Распределение итераций')
        plt.xticks(rotation=45)
        
        # График 2: Ошибки по функциям
        plt.subplot(232)
        sns.boxplot(x='Функция', y='Ошибка', data=df)
        plt.title('Распределение ошибок')
        plt.xticks(rotation=45)
        
        # График 3: Время выполнения
        plt.subplot(233)
        sns.boxplot(x='Функция', y='Время (с)', data=df)
        plt.title('Время выполнения')
        plt.xticks(rotation=45)
        
        # График 4: Влияние скорости обучения на итерации
        plt.subplot(234)
        for func in df['Функция'].unique():
            func_data = df[df['Функция'] == func]
            plt.scatter(func_data['Скорость обучения'], 
                       func_data['Итерации'], 
                       alpha=0.6, label=func)
        plt.xlabel('Скорость обучения')
        plt.ylabel('Итерации')
        plt.title('Влияние скорости обучения')
        plt.legend()
        
        # График 5: Ошибка vs Итерации
        plt.subplot(235)
        scatter = plt.scatter(df['Итерации'], df['Ошибка'], 
                             c=df['Время (с)'], cmap='viridis', 
                             alpha=0.6, s=50)
        plt.colorbar(scatter, label='Время (с)')
        plt.xlabel('Итерации')
        plt.ylabel('Ошибка')
        plt.title('Ошибка vs Итерации')
        
        # График 6: Длина пути
        plt.subplot(236)
        sns.boxplot(x='Функция', y='Длина пути', data=df)
        plt.title('Длина пути оптимизации')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.show()
        
        # Матрица корреляций
        numeric_cols = ['Итерации', 'Время (с)', 'Ошибка', 
                       'Скорость обучения', 'Длина пути']
        corr_matrix = df[numeric_cols].corr()
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', 
                   center=0, square=True)
        plt.title('Матрица корреляций')
        plt.tight_layout()
        plt.show()

# ============================================================================
# ЗАПУСК ЭКСПЕРИМЕНТОВ
# ============================================================================

def main():
    """Основная функция запуска экспериментов"""
    
    # Инициализация эксперимента
    experiment = OptimizationExperiment()
    
    # Определение тестовых наборов
    test_configs = [
        {
            'function': TestFunctions.quadratic,
            'true_min': TestFunctions.quadratic_true_min,
            'name': 'Квадратичная',
            'start_points': [
                np.array([10, 10]),
                np.array([-5, 8]),
                np.array([0, 0]),
                np.array([-10, -10])
            ],
            'learning_rates': [0.01, 0.05, 0.1, 0.2]
        },
        {
            'function': TestFunctions.rosenbrock,
            'true_min': TestFunctions.rosenbrock_true_min,
            'name': 'Розенброка',
            'start_points': [
                np.array([-1.5, 2]),
                np.array([0, 0]),
                np.array([2, -2]),
                np.array([-2, 3])
            ],
            'learning_rates': [0.001, 0.005, 0.01, 0.02]
        },
        {
            'function': TestFunctions.sphere,
            'true_min': TestFunctions.sphere_true_min,
            'name': 'Сфера',
            'start_points': [
                np.array([5, 5]),
                np.array([-3, 4]),
                np.array([7, -2]),
                np.array([-6, -6])
            ],
            'learning_rates': [0.01, 0.05, 0.1, 0.3]
        },
        {
            'function': TestFunctions.rastrigin,
            'true_min': TestFunctions.rastrigin_true_min,
            'name': 'Растригина',
            'start_points': [
                np.array([4, 4]),
                np.array([-3, 5]),
                np.array([2, -2]),
                np.array([-5, -5])
            ],
            'learning_rates': [0.001, 0.005, 0.01, 0.02]
        }
    ]
    
    # Запуск всех экспериментов
    for config in test_configs:
        experiment.run_experiment(
            function=config['function'],
            true_min_func=config['true_min'],
            function_name=config['name'],
            start_points=config['start_points'],
            learning_rates=config['learning_rates']
        )
    
    # Генерация отчета
    df_results = experiment.generate_report()
    
    # Демонстрация работы на одной функции с визуализацией
    print("\n" + "="*80)
    print("ДЕМОНСТРАЦИЯ РАБОТЫ АЛГОРИТМА НА ФУНКЦИИ РОЗЕНБРОКА")
    print("="*80)
    
    # Пример оптимизации с визуализацией
    optimizer = EnhancedGradientDescent(
        learning_rate=0.005,
        max_iter=5000,
        use_momentum=True,
        momentum=0.9
    )
    
    x0 = np.array([-1.5, 2])
    print(f"\nНачальная точка: {x0}")
    print("Оптимизация функции Розенброка...")
    
    x_opt, history = optimizer.optimize(TestFunctions.rosenbrock, x0)
    
    print(f"\nРезультаты:")
    print(f"Найденный минимум: {x_opt}")
    print(f"Значение функции: {TestFunctions.rosenbrock(x_opt):.10f}")
    print(f"Истинный минимум: {TestFunctions.rosenbrock_true_min()}")
    print(f"Итераций: {optimizer.iterations}")
    print(f"Время: {optimizer.time_elapsed:.4f} с")
    
    # Визуализация
    optimizer.plot_convergence("Функция Розенброка")
    optimizer.plot_optimization_path_2d(TestFunctions.rosenbrock, 
                                       x_range=(-2, 2), 
                                       y_range=(-1, 4))
    
    # Сравнение со встроенным алгоритмом SciPy
    print("\n" + "="*80)
    print("СРАВНЕНИЕ СО ВСТРОЕННЫМ АЛГОРИТМОМ (SciPy BFGS)")
    print("="*80)
    
    for func_name, func, true_min_func in [
        ('Квадратичная', TestFunctions.quadratic, TestFunctions.quadratic_true_min),
        ('Розенброка', TestFunctions.rosenbrock, TestFunctions.rosenbrock_true_min),
        ('Сфера', TestFunctions.sphere, TestFunctions.sphere_true_min)
    ]:
        x0 = np.array([3, 4])
        
        # Наш градиентный спуск
        gd_optimizer = EnhancedGradientDescent(learning_rate=0.05)
        gd_start = time.time()
        gd_result, _ = gd_optimizer.optimize(func, x0)
        gd_time = time.time() - gd_start
        
        # SciPy BFGS
        scipy_start = time.time()
        scipy_result = minimize(func, x0, method='BFGS', options={'maxiter': 5000})
        scipy_time = time.time() - scipy_start
        
        true_min = true_min_func()
        gd_error = np.linalg.norm(gd_result - true_min)
        scipy_error = np.linalg.norm(scipy_result.x - true_min)
        
        print(f"\n{func_name}:")
        print(f"  Градиентный спуск: ошибка={gd_error:.6f}, время={gd_time:.4f} с")
        print(f"  SciPy BFGS: ошибка={scipy_error:.6f}, время={scipy_time:.4f} с")
        print(f"  Отношение времени: {gd_time/scipy_time:.2f}")

if __name__ == "__main__":
    # Настройки отображения
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    pd.set_option('display.precision', 4)
    
    np.set_printoptions(precision=4, suppress=True)
    
    # Запуск
    main()