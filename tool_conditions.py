import numpy as np
import pandas as pd
from ansys.dyna.core import keywords as kwd
from typing import Tuple, Optional, Dict, Any, List
from enum import Enum
from dataclasses import dataclass


class ConditionType(Enum):
    """条件設定タイプ"""
    FORCED_MOTION = "forced_motion"  # 強制動作
    LOAD_APPLICATION = "load_application"  # 荷重付与

class MotionControlType(Enum):
    """強制動作の制御タイプ"""
    DISPLACEMENT = "displacement"  # 変位制御
    VELOCITY = "velocity"  # 速度制御

class StrokeMode(Enum):
    """ストロークモード"""
    FORWARD_ONLY = "forward_only"  # 往路のみ
    RECIPROCATING = "reciprocating"  # 往復動作

class FollowMode(Enum):
    """追従モード"""
    DISPLACEMENT = "displacement"  # 変位追従
    VELOCITY = "velocity"  # 速度追従

@dataclass
class PositionLimits:
    """位置制限設定"""
    max_position: float  # 最大位置
    min_position: float  # 最小位置
    
    def to_dict(self) -> Dict[str, float]:
        """辞書形式に変換"""
        return {"max": self.max_position, "min": self.min_position}

@dataclass
class VelocityLimitConfig:
    """速度制限設定"""
    leader_part_id: int  # 基準となるパートID
    limit_multiplier: float = 1.1  # 速度制限倍率（デフォルト1.1倍）

@dataclass
class FollowingConfig:
    """追従設定の設定クラス"""
    leader_pid: int  # 追従対象のパートID
    threshold_displacement: float  # 追従開始の閾値変位量
    follow_mode: FollowMode = FollowMode.DISPLACEMENT

@dataclass
class ToolConditionConfig:
    """工具条件設定の設定クラス"""
    # 基本設定
    condition_type: ConditionType
    part_id: int  # pidよりも明確
    direction: str  # dofよりも直感的（'+z', '-z'など）
    name: str  # titleよりも簡潔
    
    # 強制動作用設定
    motion_control_type: Optional[MotionControlType] = None
    displacement_amount: Optional[float] = None  # より明確
    velocity_amount: Optional[float] = None  # より明確
    motion_time: Optional[float] = None  # ramp_timeから変更
    stroke_mode: StrokeMode = StrokeMode.FORWARD_ONLY
    
    # 追従設定（強制動作時のオプション）
    following_config: Optional[FollowingConfig] = None
    
    # 荷重付与用設定
    load_amount: Optional[float] = None  # より明確
    
    # 制限条件（オプション）
    position_limits: Optional[PositionLimits] = None
    velocity_limit_config: Optional[VelocityLimitConfig] = None
    
    # カーブID設定
    base_curve_id: int = 9000  # より明確

class ToolConditionManager:
    """工具条件設定の統一管理クラス"""
    
    def __init__(self, global_config: Dict[str, Any]):
        """
        Parameters:
        global_config: 全体設定（motion_timeやhold_timeなど）
        """
        self.global_config = global_config
        self.curve_id_counter = 9000
        self.created_curves = {}
        self.created_conditions = {}
        self.leader_curves = {}  # リーダーのカーブを保存
        self.leader_motion_data = {}  # リーダーの動作データを保存
    
    def _get_next_curve_id(self) -> int:
        """次のカーブIDを取得"""
        self.curve_id_counter += 1
        return self.curve_id_counter
    
    def _store_leader_motion_data(self, config: ToolConditionConfig):
        """リーダーの動作データを保存"""
        if config.motion_control_type == MotionControlType.DISPLACEMENT:
            self.leader_motion_data[config.part_id] = {
                "type": "displacement",
                "amount": config.displacement_amount,
                "motion_time": config.motion_time or self.global_config.get("motion_time", 0.5)
            }
        elif config.motion_control_type == MotionControlType.VELOCITY:
            self.leader_motion_data[config.part_id] = {
                "type": "velocity",
                "amount": config.velocity_amount,
                "motion_time": config.motion_time or self.global_config.get("motion_time", 0.5)
            }
    
    def _calculate_velocity_limit_from_leader(self, velocity_config: VelocityLimitConfig) -> float:
        """リーダーの動作データから速度制限値を計算"""
        leader_id = velocity_config.leader_part_id
        
        if leader_id not in self.leader_motion_data:
            raise ValueError(f"リーダーパートID {leader_id} の動作データが見つかりません。リーダーを先に作成してください。")
        
        leader_data = self.leader_motion_data[leader_id]
        
        if leader_data["type"] == "displacement":
            # 変位制御の場合、最大速度を計算
            # ハーフコサイン波形の最大速度は π/(2*motion_time) * displacement_amount
            max_velocity = (np.pi / (2 * leader_data["motion_time"])) * leader_data["amount"]
        elif leader_data["type"] == "velocity":
            # 速度制御の場合、設定速度をそのまま使用
            max_velocity = leader_data["amount"]
        else:
            raise ValueError(f"未対応の動作タイプ: {leader_data['type']}")
        
        return abs(max_velocity) * velocity_config.limit_multiplier
    
    def create_tool_condition(self, config: ToolConditionConfig) -> Dict[str, Any]:
        """
        工具条件を作成する統一メソッド
        
        Returns:
        Dict: 作成された条件とカーブの辞書
        """
        if config.condition_type == ConditionType.FORCED_MOTION:
            return self._create_forced_motion_condition(config)
        elif config.condition_type == ConditionType.LOAD_APPLICATION:
            return self._create_load_application_condition(config)
        else:
            raise ValueError(f"未対応の条件タイプ: {config.condition_type}")
    
    def _create_forced_motion_condition(self, config: ToolConditionConfig) -> Dict[str, Any]:
        """強制動作条件を作成"""
        result = {"curves": {}, "conditions": {}}
        
        # 追従設定がある場合の処理
        if config.following_config:
            return self._create_following_motion_condition(config)
        
        # 通常の強制動作処理
        if config.motion_control_type == MotionControlType.DISPLACEMENT:
            result = self._create_displacement_control(config)
        elif config.motion_control_type == MotionControlType.VELOCITY:
            result = self._create_velocity_control(config)
        else:
            raise ValueError(f"motion_control_typeが指定されていません: {config}")
        
        return result
    
    def _create_displacement_control(self, config: ToolConditionConfig) -> Dict[str, Any]:
        """変位制御条件を作成"""
        curve_id = self._get_next_curve_id()
        
        stroke_curve = create_stroke_curve(
            lcid=curve_id,
            ramp_time=config.motion_time or self.global_config.get("motion_time", 0.5),
            sfo=config.displacement_amount,
            curve_type="displacement",
            stroke_mode=config.stroke_mode.value,
            title=f"{config.name} displacement curve"
        )
        
        # リーダーカーブとして保存
        self.leader_curves[config.part_id] = stroke_curve
        
        # リーダーの動作データを保存
        self._store_leader_motion_data(config)
        
        condition = create_stroke_condition(
            pid=config.part_id,
            lcid=curve_id,
            dof=config.direction,
            vad=2,  # 変位制御
            title=config.name
        )
        
        return {
            "curves": {"displacement": stroke_curve},
            "conditions": {"motion": condition}
        }
    
    def _create_velocity_control(self, config: ToolConditionConfig) -> Dict[str, Any]:
        """速度制御条件を作成"""
        curve_id = self._get_next_curve_id()
        
        velocity_curve = create_stroke_curve(
            lcid=curve_id,
            ramp_time=config.motion_time or self.global_config.get("motion_time", 0.5),
            sfo=config.velocity_amount,
            curve_type="velocity",
            stroke_mode=config.stroke_mode.value,
            title=f"{config.name} velocity curve"
        )
        
        # リーダーカーブとして保存
        self.leader_curves[config.part_id] = velocity_curve
        
        # リーダーの動作データを保存
        self._store_leader_motion_data(config)
        
        condition = create_stroke_condition(
            pid=config.part_id,
            lcid=curve_id,
            dof=config.direction,
            vad=0,  # 速度制御
            title=config.name
        )
        
        return {
            "curves": {"velocity": velocity_curve},
            "conditions": {"motion": condition}
        }
    
    def _create_load_application_condition(self, config: ToolConditionConfig) -> Dict[str, Any]:
        """荷重付与条件を作成"""
        result = {"curves": {}, "conditions": {}}
        
        # プリロードカーブを作成
        preload_curve_id = self._get_next_curve_id()
        preload_curve = create_preload_curve(
            lcid=preload_curve_id,
            title=f"{config.name} preload curve"
        )
        result["curves"]["preload"] = preload_curve
        
        # 荷重条件を作成
        load_condition = create_rigit_preload(
            pid=config.part_id,
            lcid=preload_curve_id,
            sf=config.load_amount,
            dof=config.direction,
            title=config.name
        )
        result["conditions"]["load"] = load_condition
        
        # オプション：位置制限条件
        if config.position_limits:
            limit_curves, limit_condition = self._create_position_limits(config)
            result["curves"].update(limit_curves)
            result["conditions"]["limits"] = limit_condition
        
        return result
    
    def _create_position_limits(self, config: ToolConditionConfig) -> tuple:
        """位置制限条件を作成"""
        curves = {}
        limits = config.position_limits
        
        # 最大位置制限カーブ
        max_curve_id = self._get_next_curve_id()
        max_curve = create_constant_curve(
            lcid=max_curve_id,
            sfo=limits.max_position,
            title=f"{config.name} position limit max"
        )
        curves["limit_max"] = max_curve
        
        # 最小位置制限カーブ
        min_curve_id = self._get_next_curve_id()
        min_curve = create_constant_curve(
            lcid=min_curve_id,
            sfo=limits.min_position,
            title=f"{config.name} position limit min"
        )
        curves["limit_min"] = min_curve
        
        # 速度制限カーブ（オプション）
        velocity_limit_curve_id = None
        if config.velocity_limit_config:
            velocity_limit_curve_id = self._get_next_curve_id()
            
            # リーダーの動作データから速度制限値を計算
            velocity_limit_value = self._calculate_velocity_limit_from_leader(config.velocity_limit_config)
            
            velocity_curve = create_stroke_curve(
                lcid=velocity_limit_curve_id,
                ramp_time=self.global_config.get("motion_time", 0.5),
                sfo=velocity_limit_value,
                curve_type="velocity",
                title=f"{config.name} velocity limit (based on leader)"
            )
            curves["velocity_limit"] = velocity_curve
        
        # 制限条件を作成
        limit_direction = config.direction.replace('+', '').replace('-', '')
        limit_condition = create_limit_condition(
            pid=config.part_id,
            limit_direction=limit_direction,
            lcid_max=max_curve_id,
            lcid_min=min_curve_id,
            lcid_velocity_limit=velocity_limit_curve_id,
            title=f"{config.name} limits"
        )
        
        return curves, limit_condition

    def _create_following_motion_condition(self, config: ToolConditionConfig) -> Dict[str, Any]:
        """追従動作条件を作成"""
        result = {"curves": {}, "conditions": {}}
        following = config.following_config
        
        # リーダーのカーブを取得
        if following.leader_pid not in self.leader_curves:
            raise ValueError(f"リーダーPID {following.leader_pid} のカーブが見つかりません。リーダーを先に作成してください。")
        
        leader_curve = self.leader_curves[following.leader_pid]
        
        # 追従カーブを作成
        following_lcid = self._get_next_curve_id()
        
        if following.follow_mode == FollowMode.DISPLACEMENT:
            # 変位追従
            following_curve = create_threshold_following_curve(
                lcid=following_lcid,
                threshold_displacement=following.threshold_displacement,
                reference_curve_data=leader_curve.curves,
                title=f"{config.name} following displacement curve"
            )
            
            condition = create_stroke_condition(
                pid=config.part_id,
                lcid=following_lcid,
                dof=config.direction,
                vad=2,  # 変位制御
                title=config.name
            )
            
        elif following.follow_mode == FollowMode.VELOCITY:
            # 速度追従（リーダーの速度カーブを基に閾値で追従開始）
            following_curve = self._create_velocity_following_curve(
                lcid=following_lcid,
                threshold_displacement=following.threshold_displacement,
                reference_curve_data=leader_curve.curves,
                title=f"{config.name} following velocity curve"
            )
            
            condition = create_stroke_condition(
                pid=config.part_id,
                lcid=following_lcid,
                dof=config.direction,
                vad=0,  # 速度制御
                title=config.name
            )
        
        else:
            raise ValueError(f"未対応の追従モード: {following.follow_mode}")
        
        result["curves"]["following"] = following_curve
        result["conditions"]["following"] = condition
        
        return result
    
    def _create_velocity_following_curve(self, 
                                       lcid: int,
                                       threshold_displacement: float,
                                       reference_curve_data: pd.DataFrame,
                                       title: str) -> kwd.DefineCurve:
        """
        速度追従カーブを作成
        リーダーの変位カーブから閾値到達後に同じ速度で追従するカーブを生成
        """
        # 参照カーブから時間と変位を取得
        t_ref = reference_curve_data["a1"].values
        y_ref = reference_curve_data["o1"].values
        
        # 閾値到達時刻を計算
        t_sw = None
        for i in range(len(y_ref) - 1):
            if y_ref[i] <= threshold_displacement <= y_ref[i + 1]:
                ratio = (threshold_displacement - y_ref[i]) / (y_ref[i + 1] - y_ref[i])
                t_sw = t_ref[i] + ratio * (t_ref[i + 1] - t_ref[i])
                break
        
        if t_sw is None:
            raise ValueError(f"閾値変位量 {threshold_displacement} に到達しません。")
        
        # 速度カーブを作成（閾値到達後にリーダーと同じ速度勾配）
        t_new = []
        v_new = []
        
        for i, (t, y) in enumerate(zip(t_ref, y_ref)):
            if t <= t_sw:
                # 閾値到達前は速度0
                t_new.append(t)
                v_new.append(0.0)
            else:
                # 閾値到達後はリーダーと同じ速度勾配
                if i > 0:
                    dt = t_ref[i] - t_ref[i-1]
                    dy = y_ref[i] - y_ref[i-1]
                    velocity = dy / dt if dt > 0 else 0.0
                    t_new.append(t)
                    v_new.append(velocity)
        
        # データフレームに変換
        curve_df = pd.DataFrame({"a1": t_new, "o1": v_new})
        return kwd.DefineCurve(lcid=lcid, sidr=0, curves=curve_df, title=title)

    def create_tool_set_conditions(self, tool_configs: List[ToolConditionConfig]) -> Dict[str, Any]:
        """
        複数工具の条件を一括作成（追従関係を考慮した順序で処理）
        """
        results = {}
        
        # 追従関係を考慮してソート（リーダーを先に処理）
        sorted_configs = self._sort_configs_by_dependency(tool_configs)
        
        for config in sorted_configs:
            tool_name = config.name.lower().replace(" ", "_")
            results[tool_name] = self.create_tool_condition(config)
        
        return results
    
    def _sort_configs_by_dependency(self, configs: List[ToolConditionConfig]) -> List[ToolConditionConfig]:
        """追従関係を考慮して設定をソート"""
        leaders = []
        followers = []
        
        for config in configs:
            if (config.condition_type == ConditionType.FORCED_MOTION and 
                config.following_config is not None):
                followers.append(config)
            else:
                leaders.append(config)
        
        # リーダーを先に、フォロワーを後に配置
        return leaders + followers


def _generate_half_cosine_curve(
    ramp_time: float,
    hold_time: float = 10.0,
    num_pts: int = 100
) -> Tuple[np.ndarray, np.ndarray]:
    """
    ハーフコサイン波形の時間と値の配列を生成する共通関数
    
    Parameters:
    - ramp_time: 立上げ時間 [s]
    - hold_time: 保持時間 [s]
    - num_pts: カーブの分割点数
    
    Returns:
    - (time_array, value_array): 時間配列と値配列のタプル
    """
    # ハーフコサインで 0→1 に単調立上げ
    t_ramp = np.linspace(0.0, ramp_time, num_pts)
    y_ramp = 0.5 * (1.0 - np.cos(np.pi * t_ramp / ramp_time))
    
    # 一定保持（十分に長い時間を確保）
    t = np.concatenate([t_ramp, [ramp_time, ramp_time + hold_time]])
    y = np.concatenate([y_ramp, [1.0, 1.0]])
    
    return t, y


def _generate_half_cosine_derivative_curve(
    ramp_time: float,
    hold_time: float = 10.0,
    num_pts: int = 100
) -> Tuple[np.ndarray, np.ndarray]:
    """
    ハーフコサイン波形の微分カーブの時間と値の配列を生成する共通関数
    
    Parameters:
    - ramp_time: 立上げ時間 [s]
    - hold_time: 保持時間 [s]
    - num_pts: カーブの分割点数
    
    Returns:
    - (time_array, derivative_array): 時間配列と微分値配列のタプル
    """
    # ランプ部分の微分値
    # 微分: d/dt[0.5(1-cos(πt/T))] = 0.5(π/T)sin(πt/T)
    t_ramp = np.linspace(0.0, ramp_time, num_pts)
    deriv_ramp = 0.5 * (np.pi / ramp_time) * np.sin(np.pi * t_ramp / ramp_time)
    
    # 保持部分の微分値（一定値なので微分は0）
    t = np.concatenate([t_ramp, [ramp_time, ramp_time + hold_time]])
    deriv = np.concatenate([deriv_ramp, [0.0, 0.0]])
    
    return t, deriv


def _generate_full_cosine_curve(
    cycle_time: float,
    hold_time: float = 10.0,
    num_pts: int = 100
) -> Tuple[np.ndarray, np.ndarray]:
    """
    フルコサイン波形（往復動作）の時間と値の配列を生成する共通関数
    0→1→0 の往復動作を表現
    
    Parameters:
    - cycle_time: 1サイクル時間（往復時間） [s]
    - hold_time: 保持時間 [s]
    - num_pts: カーブの分割点数
    
    Returns:
    - (time_array, value_array): 時間配列と値配列のタプル
    """
    # フルコサインで 0→1→0 の往復動作
    t_cycle = np.linspace(0.0, cycle_time, num_pts)
    y_cycle = 0.5 * (1.0 - np.cos(2.0 * np.pi * t_cycle / cycle_time))
    
    # 一定保持（十分に長い時間を確保）
    t = np.concatenate([t_cycle, [cycle_time, cycle_time + hold_time]])
    y = np.concatenate([y_cycle, [0.0, 0.0]])
    
    return t, y


def _generate_full_cosine_derivative_curve(
    cycle_time: float,
    hold_time: float = 10.0,
    num_pts: int = 100
) -> Tuple[np.ndarray, np.ndarray]:
    """
    フルコサイン波形の微分カーブの時間と値の配列を生成する共通関数
    
    Parameters:
    - cycle_time: 1サイクル時間（往復時間） [s]
    - hold_time: 保持時間 [s]
    - num_pts: カーブの分割点数
    
    Returns:
    - (time_array, derivative_array): 時間配列と微分値配列のタプル
    """
    # サイクル部分の微分値
    # 微分: d/dt[0.5(1-cos(2πt/T))] = 0.5(2π/T)sin(2πt/T) = (π/T)sin(2πt/T)
    t_cycle = np.linspace(0.0, cycle_time, num_pts)
    deriv_cycle = (np.pi / cycle_time) * np.sin(2.0 * np.pi * t_cycle / cycle_time)
    
    # 保持部分の微分値（一定値なので微分は0）
    t = np.concatenate([t_cycle, [cycle_time, cycle_time + hold_time]])
    deriv = np.concatenate([deriv_cycle, [0.0, 0.0]])
    
    return t, deriv


def create_preload_curve(
    lcid: int,
    ramp_time: float = 0.02,
    hold_time: float = 10.0,
    num_pts: int = 100,
    title: str = "Preload curve"
) -> kwd.DefineCurve:
    """
    プリロード用のハーフコサインカーブを作成
    
    Parameters:
    - lcid: カーブID
    - title: カーブのタイトル
    - ramp_time: 立上げ時間 [s]
    - hold_time: 保持時間 [s] (Noneの場合はConfig.end_timeを想定)
    - num_pts: カーブの分割点数
    """
    # 共通のハーフコサイン波形生成を使用
    t, y = _generate_half_cosine_curve(ramp_time, hold_time, num_pts)
    
    curve_df = pd.DataFrame({"a1": t, "o1": y})
    return kwd.DefineCurve(lcid=lcid, sidr=2, curves=curve_df, title=title)


def create_stroke_curve(
    lcid: int,
    ramp_time: float,
    hold_time: float = 10.0,
    sfo: float = 1.0,
    num_pts: int = 100,
    curve_type: str = "displacement",
    stroke_mode: str = "forward_only",
    title: str = "Stroke curve"
) -> kwd.DefineCurve:
    """
    ストローク用のカーブを作成（変位または速度、往路のみまたは往復）
    
    Parameters:
    - lcid: カーブID
    - ramp_time: 立上げ時間 [s] (forward_only時) または 1サイクル時間 [s] (reciprocating時)
    - hold_time: 保持時間 [s]
    - sfo: スケールファクター（y方向の倍率）
    - num_pts: カーブの分割点数
    - curve_type: カーブの種類（"displacement"または"velocity"）
    - stroke_mode: ストロークモード（"forward_only": 往路のみ, "reciprocating": 往復）
    - title: カーブのタイトル
    """
    # カーブタイプの検証
    valid_types = ["displacement", "velocity"]
    if curve_type not in valid_types:
        available = ", ".join(valid_types)
        raise ValueError(f"無効なカーブタイプ: '{curve_type}'. 利用可能: {available}")
    
    # ストロークモードの検証
    valid_modes = ["forward_only", "reciprocating"]
    if stroke_mode not in valid_modes:
        available = ", ".join(valid_modes)
        raise ValueError(f"無効なストロークモード: '{stroke_mode}'. 利用可能: {available}")
    
    # カーブタイプとストロークモードの組み合わせによる処理
    if stroke_mode == "forward_only":
        if curve_type == "displacement":
            # 変位カーブ（往路のみ）
            t, y = _generate_half_cosine_curve(ramp_time, hold_time, num_pts)
        elif curve_type == "velocity":
            # 速度カーブ（往路のみ）
            t, y = _generate_half_cosine_derivative_curve(ramp_time, hold_time, num_pts)
    elif stroke_mode == "reciprocating":
        if curve_type == "displacement":
            # 変位カーブ（往復）
            t, y = _generate_full_cosine_curve(ramp_time, hold_time, num_pts)
        elif curve_type == "velocity":
            # 速度カーブ（往復）
            t, y = _generate_full_cosine_derivative_curve(ramp_time, hold_time, num_pts)
    
    y_scaled = y * sfo
    curve_df = pd.DataFrame({"a1": t, "o1": y_scaled})

    return kwd.DefineCurve(lcid=lcid, sidr=0, curves=curve_df, title=title)


def create_threshold_following_curve(
    lcid: int,
    threshold_displacement: float,
    reference_curve_data: pd.DataFrame,
    title: str = "Threshold following curve"
) -> kwd.DefineCurve:
    """
    所定変位量に到達してから変位カーブに追従するカーブを作成
    
    Parameters:
    - lcid: カーブID
    - threshold_displacement: 追従開始の閾値変位量
    - reference_curve_data: 参照する変位カーブのDataFrame（列名: "a1"=時間, "o1"=変位）
    - title: カーブのタイトル
    
    Returns:
    - DefineCurve: 追従カーブキーワード
    """
    # 参照カーブから時間と変位を取得
    t_ref = reference_curve_data["a1"].values
    y_ref = reference_curve_data["o1"].values
    
    # 所定変位量に到達する時刻 t_sw を計算
    # 線形補間で正確な交点を求める
    t_sw = None
    y_sw = None
    
    for i in range(len(y_ref) - 1):
        if y_ref[i] <= threshold_displacement <= y_ref[i + 1]:
            # 線形補間で正確な時刻を計算
            ratio = (threshold_displacement - y_ref[i]) / (y_ref[i + 1] - y_ref[i])
            t_sw = t_ref[i] + ratio * (t_ref[i + 1] - t_ref[i])
            y_sw = threshold_displacement
            break
    
    if t_sw is None:
        raise ValueError(f"閾値変位量 {threshold_displacement} に到達しません。参照カーブの最大値: {max(y_ref)}")
    
    # 新しいカーブデータを作成
    t_new = []
    y_new = []
    
    for i, (t, y) in enumerate(zip(t_ref, y_ref)):
        if t <= t_sw:
            # スイッチ時刻以前は初期位置を保持（0）
            t_new.append(t)
            y_new.append(0.0)
        else:
            # スイッチ時刻以降は増分だけ追従
            t_new.append(t)
            y_new.append(y - y_sw)
    
    # スイッチ時刻の点を明示的に追加（不連続点を明確にするため）
    if t_sw not in t_new:
        # スイッチ時刻の直前と直後の点を追加
        t_new.insert(-len([t for t in t_ref if t > t_sw]), t_sw)
        y_new.insert(-len([t for t in t_ref if t > t_sw]), 0.0)
    
    # データフレームに変換
    curve_df = pd.DataFrame({"a1": t_new, "o1": y_new})
    # 時間順にソート
    curve_df = curve_df.sort_values("a1").reset_index(drop=True)
    
    return kwd.DefineCurve(lcid=lcid, sidr=0, curves=curve_df, title=title)


def create_constant_curve(
    lcid: int,
    sfo: float,
    title: str = "Constant curve"
) -> kwd.DefineCurve:
    """
    定数値のカーブを作成（制限条件用）
    
    Parameters:
    - lcid: カーブID
    - sfo: 定数値
    - title: カーブのタイトル
    """
    # 定数値のカーブ（時間0から大きな時間まで同じ値）
    curve_df = pd.DataFrame({
        "a1": [0.0, 1e21], 
        "o1": [sfo, sfo]
    })
    return kwd.DefineCurve(lcid=lcid, sidr=0, curves=curve_df, title=title)


def _validate_boundary_condition_params(sf: float, dof: str) -> Tuple[int, float]:
    """
    境界条件パラメータの検証と変換を行う共通関数
    
    Parameters:
    - sf: スケールファクター（正の値のみ有効）
    - dof: 方向（'+x', '+y', '+z', '-x', '-y', '-z'のみ有効）
    
    Returns:
    - (dof_number, adjusted_sf): DOF番号と調整されたスケールファクターのタプル
    """
    # sfの検証
    if sf <= 0:
        raise ValueError(f"sfは正の値である必要があります。入力値: {sf}")
    
    # 有効な方向のリスト
    valid_directions = ['+x', '+y', '+z', '-x', '-y', '-z']
    
    # dofの検証と変換
    if not isinstance(dof, str):
        raise ValueError(f"dofは文字列で指定してください。入力値: {dof}")
    
    dof_lower = dof.lower()
    if dof_lower not in valid_directions:
        available = ", ".join(valid_directions)
        raise ValueError(f"無効な方向: '{dof}'. 利用可能: {available}")
    
    # 方向の変換マップ
    direction_map = {
        '+x': 1, '+y': 2, '+z': 3,
        '-x': 1, '-y': 2, '-z': 3
    }
    
    dof_num = direction_map[dof_lower]
    adjusted_sf = sf
    
    # 負の方向の場合はスケールファクターを負にする
    if dof_lower.startswith('-'):
        adjusted_sf = -sf
    
    return dof_num, adjusted_sf


def create_rigit_preload(
    pid: int,
    lcid: int,
    sf: float,
    dof: str,
    title: str = "Rigid preload"
) -> kwd.LoadRigidBody:
    """
    剛体プリロード条件を作成
    
    Parameters:
    - pid: パートID
    - lcid: カーブID
    - sf: 荷重の大きさ（正の値のみ有効）
    - dof: 方向（'+x', '+y', '+z', '-x', '-y', '-z'のみ有効）
    - title: 境界条件のタイトル
    """
    # 共通の検証関数を使用
    dof_num, adjusted_sf = _validate_boundary_condition_params(sf, dof)
    
    return kwd.LoadRigidBody(
        pid=pid,
        lcid=lcid,
        dof=dof_num,
        sf=adjusted_sf,
        title=title
    )


def create_stroke_condition(
    pid: int,
    lcid: int,
    dof: str,
    sf: float = 1.0,
    vad: int = 2,
    title: str = "Stroke condition"
) -> kwd.BoundaryPrescribedMotion:
    """
    ストローク条件を作成
    
    Parameters:
    - pid: パートID
    - lcid: カーブID
    - dof: 方向（'+x', '+y', '+z', '-x', '-y', '-z'のみ有効）
    - sf: スケールファクター（正の値のみ有効）
    - vad: 制御方法（0: 速度, 1: 加速度, 2: 変位）
    - title: 境界条件のタイトル
    """
    # 共通の検証関数を使用
    dof_num, adjusted_sf = _validate_boundary_condition_params(sf, dof)

    # 制御方法の検証
    valid_vad = [0, 1, 2]
    if vad not in valid_vad:
        available = ", ".join(valid_vad)
        raise ValueError(f"無効な制御方法: '{vad}'. 利用可能: {available}")
    
    return kwd.BoundaryPrescribedMotion(
        pid=pid,
        lcid=lcid,
        dof=dof_num,
        sf=adjusted_sf,
        vad=vad,
        title=title
    )


def create_limit_condition(
    pid: int,
    limit_direction: str,
    lcid_max: int,
    lcid_min: int,
    lcid_velocity_limit: int = None,
    title: str = "Limit condition"
) -> kwd.ConstrainedRigidBodyStoppers:
    """
    剛体の位置制限条件を作成
    
    Parameters:
    - pid: パートID
    - limit_direction: 制限方向（'x', 'y', 'z'のみ有効）
    - lcid_max: 最大値用カーブID（既に定義済み）
    - lcid_min: 最小値用カーブID（既に定義済み）
    - lcid_velocity_limit: 速度制限用カーブID（既に定義済み）
    - title: 制限条件のタイトル
    
    Returns:
    - ConstrainedRigidBodyStoppers: 制限条件キーワード
    """
    # 方向の検証
    valid_directions = ['x', 'y', 'z']
    if not isinstance(limit_direction, str):
        raise ValueError(f"limit_directionは文字列で指定してください。入力値: {limit_direction}")
    
    direction_lower = limit_direction.lower()
    if direction_lower not in valid_directions:
        available = ", ".join(valid_directions)
        raise ValueError(f"無効な方向: '{limit_direction}'. 利用可能: {available}")
    
    # 方向のDOF番号への変換
    direction_map = {'x': 1, 'y': 2, 'z': 3}
    dir_value = direction_map[direction_lower]
    
    # 制限条件を作成
    return kwd.ConstrainedRigidBodyStoppers(
        pid=pid,
        lcmax=-lcid_max,
        lcmin=-lcid_min,
        lcvmx=lcid_velocity_limit,
        dir=dir_value,
        title=title
    )