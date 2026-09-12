"""RAMT student and teacher modules."""

from src.models.ramt.ema import EMAConfig, EMATeacherUpdater, copy_student_to_teacher, update_teacher_ema
from src.models.ramt.student import RAMTStudent, create_student
from src.models.ramt.teacher import RAMTTeacher, create_teacher_from_student

__all__ = [
    "EMAConfig",
    "EMATeacherUpdater",
    "RAMTStudent",
    "RAMTTeacher",
    "copy_student_to_teacher",
    "create_student",
    "create_teacher_from_student",
    "update_teacher_ema",
]
