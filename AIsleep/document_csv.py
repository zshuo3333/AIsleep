import pandas as pd

def find_value_in_excel(excel_file, search_column, search_value, target_column):
    # 读取Excel文件
    df = pd.read_excel(excel_file)
    
    # 查找目标值所在的行
    row = df[df[search_column] == search_value]
    
    # 如果找到匹配的行，返回目标列的值
    if not row.empty:
        return row[target_column].values[0]
    else:
        return None  # 如果没有找到，返回None

# 示例使用
excel_file = r"C:\\Users\\SaberShuo\\Desktop\\report\\data.xlsx"  # 使用原始字符串处理路径中的反斜杠
search_column = 'mros-nsrrid'  # 假设要查找'cfs-nsrrid'列
search_value = 'AA0003'   # 假设要查找'cfs-nsrrid'列中的'800002'
target_column = 'mros-osa'   # 假设要返回'cfs-osa'列对应行的数据

result = find_value_in_excel(excel_file, search_column, search_value, target_column)
print(result)
