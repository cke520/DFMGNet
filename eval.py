# eval.py
import os
import cv2
import argparse
import pandas as pd
import numpy as np
from tqdm import tqdm
import py_sod_metrics
import warnings

# 屏蔽 py_sod_metrics 烦人的警告，保持终端干净
warnings.filterwarnings('ignore', category=UserWarning, module='py_sod_metrics')


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluation for COD Tasks")
    # 直接对齐 test.py 的路径设置
    parser.add_argument('--gt_root', type=str, default='../Data/COD/test/', help='GT数据的根目录')
    parser.add_argument('--pred_root', type=str, default='./final/COD_result/', help='test.py 保存的预测结果根目录')
    parser.add_argument('--datasets', type=str, nargs='+', default=['CAMO', 'CHAMELEON', 'COD10K', 'NC4K'],
                        help='要评估的数据集列表')
    return parser.parse_args()


def evaluate():
    opt = parse_args()

    results_list = []
    print("\n" + "=" * 90)
    print(f">>> Start Evaluation for COD Task")
    print(f"    GT Root:   {os.path.abspath(opt.gt_root)}")
    print(f"    Pred Root: {os.path.abspath(opt.pred_root)}")
    print("=" * 90 + "\n")

    for dname in opt.datasets:
        # 精准对齐 test.py 中的目录结构
        gt_dir = os.path.join(opt.gt_root, dname, 'GT')
        pred_dir = os.path.join(opt.pred_root, dname)

        # 检查预测文件夹和GT文件夹是否存在
        if not os.path.exists(pred_dir):
            print(f"[Skip] 预测文件夹不存在: {pred_dir}")
            continue
        if not os.path.exists(gt_dir):
            print(f"[Skip] GT文件夹不存在: {gt_dir}")
            continue

        # 初始化 py_sod_metrics 的五大核心指标计算器 (加入了 Weighted F-measure)
        MAE = py_sod_metrics.MAE()
        SM = py_sod_metrics.Smeasure()
        FM = py_sod_metrics.Fmeasure()
        EM = py_sod_metrics.Emeasure()
        WFM = py_sod_metrics.WeightedFmeasure()  # <--- 新增的 wF 计算器

        valid_files = 0
        print(f"Evaluating {dname}...")

        # 获取 GT 文件夹下所有的图片
        gt_files = [f for f in os.listdir(gt_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

        for gt_name in tqdm(gt_files, desc=f"  [Processing]", ncols=100, leave=False):
            gt_path = os.path.join(gt_dir, gt_name)

            # 智能匹配预测图 (去扩展名匹配，兼容 png/jpg 差异)
            base_name = os.path.splitext(gt_name)[0]
            pred_path = None

            # test.py 默认保存的是原始名称或png
            possible_preds = [
                os.path.join(pred_dir, base_name + '.png'),
                os.path.join(pred_dir, base_name + '.jpg'),
                os.path.join(pred_dir, gt_name)
            ]

            for p in possible_preds:
                if os.path.exists(p):
                    pred_path = p
                    break

            if not pred_path:
                # 找不到对应的预测图则跳过
                continue

            # 以灰度图模式读取
            gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
            pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)

            if gt is None or pred is None:
                continue

            # 确保预测图与GT尺寸绝对一致
            if pred.shape != gt.shape:
                pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)

            # 步进计算指标
            MAE.step(pred, gt)
            SM.step(pred, gt)
            FM.step(pred, gt)
            EM.step(pred, gt)
            WFM.step(pred, gt)  # <--- 将图片送入 wF 计算器
            valid_files += 1

        # ==========================================
        # 结果提取与统计
        # ==========================================
        if valid_files > 0:
            sm = SM.get_results()['sm']
            mae = MAE.get_results()['mae']
            wfm = WFM.get_results()['wfm']  # <--- 提取 wF 指标结果

            # F-measure 提取 max 和 mean
            fm_res = FM.get_results()['fm']
            maxF = fm_res['curve'].max()
            meanF = fm_res['curve'].mean()

            # E-measure 提取 max 和 mean
            em_res = EM.get_results()['em']
            maxE = em_res['curve'].max()
            meanE = em_res['curve'].mean()

            # 控制台输出 (增加了 wF)
            print(f"  [{dname:<10}] Images: {valid_files} | "
                  f"S-m: {sm:.4f} | wF: {wfm:.4f} | maxF: {maxF:.4f} | meanF: {meanF:.4f} | "
                  f"maxE: {maxE:.4f} | meanE: {meanE:.4f} | MAE: {mae:.4f}")

            # 写入结果字典列表
            results_list.append({
                'Dataset': dname,
                'S-m': round(sm, 4),
                'wF': round(wfm, 4),  # <--- 存入字典
                'maxF': round(maxF, 4),
                'meanF': round(meanF, 4),
                'maxE': round(maxE, 4),
                'meanE': round(meanE, 4),
                'MAE': round(mae, 4)
            })
        else:
            print(f"  [{dname:<10}] [Warning] 没有找到匹配的评估文件，请检查预测图是否正确生成。")

    # ==========================================
    # 保存至 Excel
    # ==========================================
    if results_list:
        df = pd.DataFrame(results_list)
        # 规范写入 Excel 的列序，严格符合顶会论文表格标准（包含 wF）
        df = df[['Dataset', 'S-m', 'wF', 'maxF', 'meanF', 'maxE', 'meanE', 'MAE']]

        save_file = 'COD_Evaluation_Results.xlsx'
        df.to_excel(save_file, index=False)
        print("\n" + "=" * 90)
        print(f">>> Evaluation Complete! Excel Report saved to: {os.path.abspath(save_file)}")
        print("=" * 90)
    else:
        print("\n>>> 未评估任何数据集，请检查路径。")


if __name__ == '__main__':
    evaluate()