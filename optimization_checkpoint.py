"""
优化断点续传模块
支持在优化过程中保存和恢复状态
"""

import os
import pickle
import gzip
import logging
from datetime import datetime
from typing import Optional, Dict, Any
from pathlib import Path

logger = logging.getLogger(__name__)


class CheckpointCallback:
    """检查点回调类，用于在优化过程中保存状态"""

    def __init__(self, checkpoint_dir: str, code_id: str, save_interval: int = 1):
        """
        Args:
            checkpoint_dir: 检查点保存目录
            code_id: 品种代码ID
            save_interval: 保存间隔（每N代保存一次）
        """
        self.checkpoint_dir = checkpoint_dir
        self.code_id = code_id
        self.save_interval = save_interval
        self.last_save_gen = 0
        self.best_checkpoint_path = None
        self.final_checkpoint_path = None

        # 创建检查点目录
        os.makedirs(checkpoint_dir, exist_ok=True)

    def __call__(self, algorithm):
        """
        每一代调用一次，保存检查点（gzip压缩）

        Args:
            algorithm: 优化算法对象
        """
        current_gen = algorithm.n_gen
        problem = algorithm.problem

        # 检查是否需要保存
        should_save = (current_gen - self.last_save_gen) >= self.save_interval

        if should_save:
            try:
                # 生成检查点文件名
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                checkpoint_name = f"{self.code_id}_gen{current_gen}_{timestamp}.pkl.gz"
                checkpoint_path = os.path.join(self.checkpoint_dir, checkpoint_name)

                # 保存检查点（gzip压缩）
                checkpoint_data = {
                    'algorithm': algorithm,
                    'n_gen': current_gen,
                    'timestamp': datetime.now().isoformat(),
                    'code_id': self.code_id,
                    'pop_size': algorithm.pop_size,
                    'problem': problem
                }

                with gzip.open(checkpoint_path, 'wb', compresslevel=6) as f:
                    pickle.dump(checkpoint_data, f)

                logger.info(f"✅ 已保存检查点: {checkpoint_name}")
                self.last_save_gen = current_gen
                self.best_checkpoint_path = checkpoint_path

                # 清理旧检查点（保留最近的3个）
                self._cleanup_old_checkpoints(keep=3)

            except Exception as e:
                logger.error(f"❌ 保存检查点失败: {e}")

    def save_final(self, algorithm):
        """保存最终检查点（gzip压缩）"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            final_name = f"{self.code_id}_FINAL_gen{algorithm.n_gen}_{timestamp}.pkl.gz"
            final_path = os.path.join(self.checkpoint_dir, final_name)

            checkpoint_data = {
                'algorithm': algorithm,
                'n_gen': algorithm.n_gen,
                'timestamp': datetime.now().isoformat(),
                'code_id': self.code_id,
                'is_final': True,
                'problem': algorithm.problem
            }

            # 使用gzip压缩保存
            with gzip.open(final_path, 'wb', compresslevel=6) as f:
                pickle.dump(checkpoint_data, f)

            self.final_checkpoint_path = final_path

            # 计算压缩后的文件大小
            file_size_mb = os.path.getsize(final_path) / (1024 * 1024)
            logger.info(f"✅ 已保存压缩检查点: {final_name} (大小: {file_size_mb:.2f}MB)")

        except Exception as e:
            logger.error(f"❌ 保存最终检查点失败: {e}")

    def _cleanup_old_checkpoints(self, keep: int = 3):
        """清理旧的检查点文件，保留最近的keep个（支持gzip格式）"""
        try:
            # 获取所有检查点文件（支持.pkl.gz和.pkl格式）
            pattern = f"{self.code_id}_gen"
            checkpoints = [
                f for f in os.listdir(self.checkpoint_dir)
                if f.startswith(pattern) and (f.endswith('.pkl.gz') or f.endswith('.pkl')) and 'FINAL' not in f
            ]

            # 按修改时间排序
            checkpoints.sort(
                key=lambda x: os.path.getmtime(os.path.join(self.checkpoint_dir, x)),
                reverse=True
            )

            # 删除旧文件
            for old_checkpoint in checkpoints[keep:]:
                old_path = os.path.join(self.checkpoint_dir, old_checkpoint)
                os.remove(old_path)
                logger.debug(f"已清理旧检查点: {old_checkpoint}")

        except Exception as e:
            logger.warning(f"清理旧检查点时出错: {e}")


def load_checkpoint(checkpoint_path: str) -> Dict[str, Any]:
    """
    加载检查点文件（自动检测gzip压缩）

    Args:
        checkpoint_path: 检查点文件路径

    Returns:
        检查点数据字典
    """
    try:
        # 自动检测文件是否为gzip格式
        if checkpoint_path.endswith('.gz'):
            # 读取gzip压缩文件
            with gzip.open(checkpoint_path, 'rb') as f:
                checkpoint_data = pickle.load(f)
        else:
            # 读取普通pickle文件
            with open(checkpoint_path, 'rb') as f:
                checkpoint_data = pickle.load(f)

        logger.info(f"✅ 成功加载检查点: {os.path.basename(checkpoint_path)}")
        logger.info(f"   - 代数: {checkpoint_data['n_gen']}")
        logger.info(f"   - 时间: {checkpoint_data['timestamp']}")

        return checkpoint_data

    except FileNotFoundError:
        logger.error(f"❌ 检查点文件不存在: {checkpoint_path}")
        raise
    except Exception as e:
        logger.error(f"❌ 加载检查点失败: {e}")
        raise


def find_latest_checkpoint(checkpoint_dir: str, code_id: str) -> Optional[str]:
    """
    查找最新的检查点文件（支持gzip格式）

    Args:
        checkpoint_dir: 检查点目录
        code_id: 品种代码ID

    Returns:
        最新检查点文件的路径，如果没有找到则返回None
    """
    try:
        # 优先查找FINAL检查点（支持.pkl.gz和.pkl格式）
        final_checkpoints = [
            f for f in os.listdir(checkpoint_dir)
            if f.startswith(f"{code_id}_FINAL") and (f.endswith('.pkl.gz') or f.endswith('.pkl'))
        ]

        if final_checkpoints:
            # 返回最新的FINAL检查点
            final_checkpoints.sort(
                key=lambda x: os.path.getmtime(os.path.join(checkpoint_dir, x)),
                reverse=True
            )
            return os.path.join(checkpoint_dir, final_checkpoints[0])

        # 如果没有FINAL，查找最新的普通检查点
        checkpoints = [
            f for f in os.listdir(checkpoint_dir)
            if f.startswith(f"{code_id}_gen") and (f.endswith('.pkl.gz') or f.endswith('.pkl'))
        ]

        if checkpoints:
            checkpoints.sort(
                key=lambda x: os.path.getmtime(os.path.join(checkpoint_dir, x)),
                reverse=True
            )
            latest = checkpoints[0]
            return os.path.join(checkpoint_dir, latest)

        return None

    except Exception as e:
        logger.error(f"查找检查点时出错: {e}")
        return None


def resume_optimization(
    checkpoint_path: str,
    additional_n_gen: int,
    output_dir: str
):
    """
    从检查点恢复优化（支持gzip压缩格式）

    Args:
        checkpoint_path: 检查点文件路径
        additional_n_gen: 额外运行的代数
        output_dir: 输出目录

    Returns:
        优化结果对象
    """
    from pymoo.optimize import minimize
    from pymoo.termination import get_termination

    # 加载检查点（自动检测压缩格式）
    checkpoint_data = load_checkpoint(checkpoint_path)

    algorithm = checkpoint_data['algorithm']
    problem = checkpoint_data['problem']
    current_gen = checkpoint_data['n_gen']
    code_id = checkpoint_data['code_id']

    logger.info(f"从第 {current_gen} 代恢复优化，继续运行 {additional_n_gen} 代...")

    # 创建新的检查点回调
    checkpoint_dir = os.path.join(output_dir, "checkpoints")
    callback = CheckpointCallback(checkpoint_dir, code_id, save_interval=1)

    # 继续优化
    res = minimize(
        problem,
        algorithm,
        termination=get_termination("n_gen", current_gen + additional_n_gen),
        seed=42,
        verbose=1,
        callback=callback
    )

    # 保存最终检查点
    callback.save_final(algorithm)

    logger.info(f"✅ 优化恢复完成！总代数: {algorithm.n_gen}")

    return res


def list_available_checkpoints(checkpoint_dir: str, code_id: str = None) -> list:
    """
    列出可用的检查点文件（支持gzip格式）

    Args:
        checkpoint_dir: 检查点目录
        code_id: 可选，筛选特定品种代码

    Returns:
        检查点信息列表
    """
    try:
        if not os.path.exists(checkpoint_dir):
            logger.warning(f"检查点目录不存在: {checkpoint_dir}")
            return []

        checkpoints = []
        for filename in os.listdir(checkpoint_dir):
            if filename.endswith('.pkl.gz') or filename.endswith('.pkl'):
                if code_id and not filename.startswith(code_id):
                    continue

                filepath = os.path.join(checkpoint_dir, filename)
                stat = os.stat(filepath)

                try:
                    # 尝试读取检查点信息（自动检测压缩格式）
                    if filepath.endswith('.gz'):
                        with gzip.open(filepath, 'rb') as f:
                            data = pickle.load(f)
                    else:
                        with open(filepath, 'rb') as f:
                            data = pickle.load(f)

                    checkpoints.append({
                        'filename': filename,
                        'path': filepath,
                        'size_mb': stat.st_size / (1024 * 1024),
                        'modified': datetime.fromtimestamp(stat.st_mtime).isoformat(),
                        'n_gen': data.get('n_gen', 'Unknown'),
                        'timestamp': data.get('timestamp', 'Unknown'),
                        'is_final': data.get('is_final', False)
                    })

                except Exception as e:
                    logger.debug(f"无法读取检查点 {filename}: {e}")
                    continue

        # 按修改时间排序
        checkpoints.sort(key=lambda x: x['modified'], reverse=True)

        return checkpoints

    except Exception as e:
        logger.error(f"列出检查点时出错: {e}")
        return []
